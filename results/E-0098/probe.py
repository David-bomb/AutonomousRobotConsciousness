"""Контрфактический замер по публичному BlindView на замороженных SARSA."""
import sys
from collections import Counter
from pathlib import Path

from study import (ARMS, BLOCKS, CONFIG, DIRECTIONS, E96, E97, HERE, RESULTS,
                   StudyRide, digest, learning, lines, read, save, torch, trainer)


def inside(view):
    x,y=view.position
    w,h=len(view.memory[0]),len(view.memory)
    return [i for i,move in enumerate(DIRECTIONS)
            if 0<=x+move.value[0]<w and 0<=y+move.value[1]<h]


def network(weights):
    model=learning.Learner(CONFIG.copy()).net
    model.load_state_dict(torch.load(weights,weights_only=True,map_location="cuda")["state"])
    return model.eval()


def raw_scores(model,views):
    return model(*trainer.tensors([trainer.encode(v) for v in views])).tolist()


def best(q,allowed):
    return max(allowed,key=q.__getitem__)


@torch.no_grad()
def trips(model,rows,reward,mode):
    completed=[]
    for offset in range(0,len(rows),16):
        active=[(StudyRide(r,reward),[],False) for r in rows[offset:offset+16]]
        cache={}
        while active:
            views=[ride.view() for ride,_,_ in active]
            missing=list(dict.fromkeys(v for v in views if v not in cache))
            if missing:
                cache.update(zip(missing,raw_scores(model,missing)))
            pending=[]
            for (ride,changes,intervened),v in zip(active,views):
                q=cache[v]
                greedy=best(q,range(8))
                override=mode=="bounds" or (mode=="once" and not intervened and v.moved is False)
                action=best(q,inside(v)) if override else greedy
                if override and mode=="once":
                    intervened=True
                if action!=greedy:
                    changes.append([ride.env.steps+1,greedy,action])
                if ride.step(action)[1]:
                    rec=ride.record()
                    rec["changes"]=changes
                    rec["location"]=ride.row.get("location")
                    completed.append(rec)
                else:
                    pending.append((ride,changes,intervened))
            active=pending
    assert len(completed)==len(rows)==len({r["name"] for r in completed})
    return sorted(completed,key=lambda r:r["name"])


def counts(rows):
    return dict(n=len(rows),finishes=sum(r["success"] for r in rows),qualified=sum(r["qualified"] for r in rows),
                exact=sum(r["success"] and r["steps"]==r["shortest"] for r in rows),
                bumps=sum(r["bumps"] for r in rows),commands=sum(r["steps"] for r in rows),
                replacements=sum(len(r["changes"]) for r in rows),status=dict(Counter(r["status"] for r in rows)))


@torch.no_grad()
def focus():
    row=next(r for r in lines(E96/"stage.jsonl") if r["name"]=="c96-stage-p2-004")
    result={}
    for base,key in ((E96,"excess-v1"),(E97,"log-v1")):
        root=base/key
        checkpoints={}
        for tier,n in BLOCKS:
            weights=root/f"p{tier}-n{n}"/"weights.pt"
            model=network(weights)
            ride=StudyRide(row,key)
            previous_view=None
            trace=[]
            for t in range(3):
                view=ride.view()
                q=raw_scores(model,[view])[0]
                trace.append(dict(step=t,pos=view.position,offset=(view.dx,view.dy),window=view.window,
                                  last=view.last_move.name if view.last_move else None,moved=view.moved,
                                  same_view_as_previous=view==previous_view,q=dict(zip((m.name for m in DIRECTIONS),q)),
                                  greedy=DIRECTIONS[best(q,range(8))].name,
                                  bounded=DIRECTIONS[best(q,inside(view))].name))
                previous_view=view
                if t<2:
                    ride.step(7)  # Identical blocked NW action for the counterfactual Q comparison.
            checkpoints[f"p{tier}-n{n}"]=trace
        runs={mode:trips(model,[row],key,mode)[0] for mode in ("greedy","once","bounds")}
        result[key]=dict(checkpoints=checkpoints,interventions=runs)
    save(HERE/"focus.json",result)
    for key,entry in result.items():
        print(key,entry["checkpoints"]["p2-n80"],[(m,r["commands"],r["status"]) for m,r in entry["interventions"].items()])


def archived(base,arm):
    if base==E96:
        source={f"p{item['tier']}":base/item["rides"] for item in read(base/"final-fields.json")[arm]}
    else:
        source={f"p{k}":base/v for k,v in read(base/"result.json")["fields"].items()}
    source["transfer"]=base/arm/"transfer/rides.json"
    return source


def evaluate_all(only=None):
    assert digest(HERE/"diagnostic-fields.json")==read(HERE/"registration.json")["fields"]
    stages=lines(E96/"stage.jsonl")
    sets={f"p{tier}":[r for r in stages if r["tier"]==tier] for tier in (1,2,3)}
    sets["transfer"]=[r for r in lines(RESULTS/"E-0095/data/stage.jsonl") if r["stage"]==1]
    sets["novel"]=read(HERE/"diagnostic-fields.json")
    final={}
    for arm,seed in [("excess-v1",95002),("log-v1",95002),*ARMS]:
        name=f"{arm}-{seed}"
        if only and name not in only:
            continue
        old=seed==95002 and arm!="finish-only"
        base=(E96 if arm=="excess-v1" else E97) if old else HERE
        weights=(base/arm if old else HERE/name)/"p2-n80/weights.pt"
        model=network(weights)
        reference=archived(base,arm) if old else {"p2":weights.parent/"stage/rides.json"}
        folder=HERE/"evaluations"/name
        folder.mkdir(parents=True,exist_ok=True)
        save(folder/"registration.json",dict(weights=digest(weights),code=digest(Path(__file__)),
             maps={k:[r["name"] for r in rows] for k,rows in sets.items()},modes=["greedy","bounds"]))
        final[name]={}
        for key,rows in sets.items():
            groups={}
            for mode in ("greedy","bounds"):
                samples=trips(model,rows,arm,mode)
                if mode=="greedy" and key in reference:
                    expected={r["name"]:r for r in read(reference[key])}
                    assert all((r["commands"],r["status"])==(expected[r["name"]]["commands"],expected[r["name"]]["status"]) for r in samples)
                if mode=="bounds":
                    assert all(r["bumps"]==0 for r in samples)
                save(folder/f"{key}-{mode}.json",samples)
                groups[mode]=samples
            before,after=groups["greedy"],groups["bounds"]
            comp={k:counts(v) for k,v in groups.items()}
            assert [r["name"] for r in before]==[r["name"] for r in after]
            for label,pair in (("gains",(0,1)),("losses",(1,0))):
                comp[label]=[a["name"] for a,b in zip(before,after) if (a["success"],b["success"])==pair]
            if key=="novel":
                comp["strata"]={location:{m:counts([r for r in group if r["location"]==location])
                                            for m,group in groups.items()} for location in ("corner","edge","inside")}
            final[name][key]=comp
        save(folder/"summary.json",final[name])
        print(name,[(k,v["greedy"]["finishes"],v["bounds"]["finishes"]) for k,v in final[name].items()],flush=True)
    if only is None:
        save(HERE/"evaluation.json",final)


if __name__=="__main__":
    if sys.argv[1:]==["focus"]:
        focus()
    elif sys.argv[1:]==["all"]:
        evaluate_all()
    elif sys.argv[1:]==["original-seed"]:
        evaluate_all({"excess-v1-95002","log-v1-95002","finish-only-95002"})
    else:
        raise SystemExit("Pass focus, original-seed or all")
