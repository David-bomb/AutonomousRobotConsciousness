"""Построить проверенные вложенные старты к настоящему B по одному реальному следу от B."""
from collections import Counter,defaultdict
from pathlib import Path
import torch
from frontier_data import FOLDER,register_row,shape
from maze.grid import wave
from orientation37_transfer import PARENT
from orientation_exploration import collect
from protocol import HERE,SEED,course,digest,read
from retry_candidates import rides
from reverse_own_traces import OPPOSITE,reversed_row
from reverse_unreached_exploration import OUT as OBS
from train_policy_drift import network

OUT=HERE/"observed-finish-ladders"
TIERS=((6,8),(10,12),(14,16),(20,24),(26,32),(33,40),(41,48))


def register():
    assert read(OBS/"pilot.json")["expand"]
    spec=dict(driver=digest(Path(__file__)),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
              pilot=digest(OBS/"pilot.json"),collection=digest(OBS/"registration.json"),actor=digest(PARENT/"weights.pt"),tiers=TIERS,
              design="Keep original B, stations, grid and native initial stocks. On each of the 235 previously unresolved "
              "train geometries and all 40 disjoint held geometries use one greedy and first 16 real dev37 trips from B toward "
              "A (the same sampling stream per parent). Split each tape at returns to B. For each excursion take the first "
              "ordinary floor in each successive geometric band, requiring every earlier band. Rank excursions by depth, "
              "then fewer real moved edges at the last band. Check up to four from distinct (trial, excursion). Accept a "
              "shifted A only when its shortest physically feasible length is in the declared band and physically replaying "
              "the actual inverted moved edges terminates exactly on original B. All intermediate starts lie on the SAME "
              "successful observed suffix, in order. Fresh regular stock and memory on every graded start. Evaluate the "
              "single dev37 network directly at every retained starting point. Use map-level training data only, never the "
              "recorded witness moves as policy labels. Original A may lie off the constructed ladder, score it separately. "
              "Consider course adaptation if >=50 train and >=8 held parents have a common 8/12/16/24 chain, from >=4 and "
              ">=3 families respectively, and train 9-16 or 17-24 results show at least ten paired near-only successes.")
    course.register(OUT/"registration.json",spec)


def excursions(row,back,tapes):
    b=course.locate(row["grid"],"B")
    dist={p:d for p,d,_ in wave(row["grid"],[b])}
    out=[]
    for j,tape in enumerate(tapes):
        env=course.CourseRide(back)
        path=[]
        spots=[]
        begin=0
        def finish():
            if spots: out.append((j,begin,tuple(path[:spots[-1][1]]),tuple(spots)))
        for i,c in enumerate(tape["commands"]):
            before=env.env.position
            assert env.step(int(c))[1]==(i+1==tape["steps"])
            p=env.env.position
            if p==before: continue
            if p==b:
                finish()
                path,spots,begin=[],[],i+1
                continue
            path.append(OPPOSITE[int(c)])
            if len(spots)<len(TIERS) and row["grid"][p[1]][p[0]]==".":
                lo,hi=TIERS[len(spots)]
                if lo<=dist[p]<=hi: spots.append((p,len(path),dist[p]))
        finish()
        assert env.record()==tape
    return sorted(out,key=lambda item:(-len(item[3]),len(item[2]),item[0],item[1]))


def ladder(row,back,tapes):
    best=[]
    chosen=None
    tries=0
    for j,begin,path,places in excursions(row,back,tapes)[:4]:
        if len(places)<=len(best): break
        tries+=1
        current=[]
        ax,ay=course.locate(row["grid"],"A")
        for tier,((x,y),t,d) in enumerate(places):
            lo,hi=TIERS[tier]
            grid=[list(v) for v in row["grid"]]
            grid[ay][ax]="."
            grid[y][x]="A"
            child=register_row(dict(row,name=f"{row['name']}-observed-to-B-{hi}",grid=["".join(v) for v in grid],
                                    shortest=d,parent=row["name"]))
            if child is None or not lo<=child["feasible_length"]<=hi: break
            witness=list(reversed(path[:t]))
            sim=course.CourseRide(child)
            for step,cmd in enumerate(witness,1):
                if sim.step(cmd)[1]: break
            actual=sim.record()
            if not actual["success"] or actual["steps"]!=len(witness): break
            assert actual["bumps"]==0 and actual["commands"]=="".join(map(str,witness))
            if current: assert actual["commands"].endswith(current[-1]["witness"]["commands"])
            assert shape(child["grid"])==row["geometry"] and all(child[k]==row[k] for k in ("fuel","health"))
            current.append(dict(band=hi,row=child,witness=actual))
        if len(current)>len(best): best,chosen=current,dict(trial=j,excursion_start=begin)
    return dict(levels=best,chosen=chosen,checked_excursions=tries)


def process(split):
    register()
    torch.set_num_threads(1)
    net=network(PARENT/"weights.pt")
    rows={r["task_id"]:r for r in read(FOLDER/("probe.json" if split=="held" else "train.json"))["native"]}
    source=None
    if split=="train":
        source=read(OBS/"result.json")
        ids=sorted(source["cases"])
        assert len(ids)==235
    else:
        ids=sorted(rows)
        assert len(ids)==40
    files={}
    profile=defaultdict(Counter)
    adjacent=defaultdict(Counter)
    families=Counter()
    for tid in ids:
        if (HERE/"verified-target.json").exists(): return
        row=rows[tid]
        dest=OUT/split/"cases"/(tid+".json")
        if not dest.exists():
            back=reversed_row(row)
            if split=="train":
                raw=OBS/"cases"/(tid+".json")
                assert digest(raw)==source["cases"][tid]
                tapes=read(raw)["back"][:17]
            else:
                raw=OUT/split/"reverse"/(tid+".json")
                if not raw.exists():
                    course.register(raw,dict(rides=[*rides(net,[back],0.,SEED),*collect(net,back,[f"E103-unreached-bidirectional/{tid}/{n}" for n in range(16)])]))
                tapes=read(raw)["rides"]
            seq=ladder(row,back,tapes)
            qs=seq["levels"]
            if qs:
                greedy=rides(net,[v["row"] for v in qs],0.,SEED)
                for v,tr in zip(qs,greedy,strict=True): v["greedy"]=tr
            course.register(dest,dict(parent=tid,source=digest(raw),family=row["family"],**seq))
        data=read(dest)
        files[tid]=digest(dest)
        levels=data["levels"]
        if len(levels)>=4: families[row["family"]]+=1
        for level in levels:
            profile[str(level["band"])].update(n=1,won=level["greedy"]["success"])
        for l,h in zip(levels,levels[1:]):
            x,y=l["greedy"]["success"],h["greedy"]["success"]
            adjacent[f"{l['band']}/{h['band']}"].update(n=1,both=x and y,near_only=x and not y,far_only=y and not x,neither=not x and not y)
    course.register(OUT/split/"result.json",dict(registration=digest(OUT/"registration.json"),files=files,profile=profile,adjacent=adjacent,chains24=families))
    print("Genuine nested tasks leading to original B",split,dict(profile),"24-move chains",sum(families.values()),flush=True)


def finalize():
    a,b=[read(OUT/k/"result.json") for k in ("train","held")]
    assert set(a["files"]).isdisjoint(b["files"])
    fs,hs=a["chains24"],b["chains24"]
    deficits=max((a["adjacent"].get(key,{}).get("near_only",0) for key in ("12/16","16/24")),default=0)
    gate=sum(fs.values())>=50 and sum(hs.values())>=8 and len(fs)>=4 and len(hs)>=3 and deficits>=10
    course.register(OUT/"result.json",dict(train=digest(OUT/"train/result.json"),held=digest(OUT/"held/result.json"),
                    train_chains=sum(fs.values()),held_chains=sum(hs.values()),paired_near_only=deficits,eligible=gate))
    print("Nested original-B curriculum eligible",gate,flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--held"]: process("held")
    elif sys.argv[1:]==["--train"]:
        process("train")
        if not (HERE/"verified-target.json").exists(): finalize()
    else: raise SystemExit("Use --held or --train")
