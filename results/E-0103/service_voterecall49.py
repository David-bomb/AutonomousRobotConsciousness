"""Синтез весов на стартах фазы 197. Одна проверяемая точка решения на задачу."""
from collections import defaultdict
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, course, digest, read, SEED
from service_grouprecall49 import WEIGHTS
from service_radial47 import policy, ONLINE, TARGET
from service_detour48 import gap
from frontier_data import FOLDER
from service_lesson48 import PARAMS
import service_head_training as head
import service_window_training as window
import service_compact48 as compact

OUT = HERE/"voterecall49"
PREVIOUS = "startdelta49"
DATA = HERE/"group-retention197/first-choice"
SOURCES = {"original":"postwake48","minus100":"post49/minus100","minus50":"post49/minus50","separate":"postrecall49/separate"}
COLUMNS = list(range(615,624))
STEPS = (8,32,128)
LR = .001
PRESERVE = 80.
MARGIN = .025
METHODS = ("frequent","verified","closest")
FILES = ("service_groupchoice","service_groupretention","service_grouprecall49","service_postwake48",
         "service_post49","service_postrecall49","service_post48","service_detour48","service_compact48",
         "service_head_training","service_window_training","service_lesson48","own_grpo_transfer",
         "pooled_groups","objectives","night")


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights={k:digest(f/"weights.pt") for k,f in WEIGHTS.items()},
        code={f+".py":digest(HERE/(f+".py")) for f in FILES}, earlier=digest(DATA/"result.json"),
        baseline={k:digest(HERE/f/"result.json") for k,f in SOURCES.items()},cases=digest(OUT/"targets.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"), methods=METHODS,
        columns_prepare=COLUMNS, steps=STEPS, lr=LR, preserve=PRESERVE, margin=MARGIN,
        columns=PARAMS["service"], T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Warm synthesis for each of the four original phase 197 networks using train observations only. "
               "Compare the most frequent first deviation on successful exploratory rides vs most frequent "
               "verified sufficient deviation vs the closest sufficient action in logits. Exactly one decision "
               "per task, restricted to tasks with a sufficient change at a reachable state. Exclude positions "
               "after a repeated input. Equal task weights. Maintain greedy decisions on all prior training wins. "
               "Deduplicate identical sets by actor, report changes separately. GRPO on four direct parents and "
               "every unique preparation at 32 steps plus any reaching 50. Retest best above 48 with its own "
               "parent at the second seed. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def bank(actor):
    if actor=="original":
        from service_postwake48 import verified
        return verified()[0]
    if actor=="separate":
        from service_postrecall49 import verified
    else:
        from service_post49 import verified
    return verified(actor)[0]


def prepare(actor,device):
    result=read(DATA/"result.json")
    assert result["registration"]==digest(DATA/"registration.json")
    proof=read(DATA/"registration.json")
    assert proof["code"]==digest(HERE/"service_groupchoice.py") and proof["train"]==digest(FOLDER/"train.json")
    assert proof["actors"][actor]==digest(WEIGHTS[actor]/"weights.pt")
    assert result["tables"][actor]["source"]==digest(DATA/f"{actor}.json")
    z=bank(actor)
    tasks=[x["task_id"]for x in read(FOLDER/"train.json")["native"]]
    positions={(tasks[i],s):j for j,(i,s)in enumerate(zip(z["index"].tolist(),z["step"].tolist(),strict=True))}
    assert len(positions)==len(z["index"])
    protected=z["won"]>0
    table=defaultdict(dict)
    skipped=0
    for v in result["events"]:
        if v["actor"]!=actor:
            continue
        key=(v["task"],v["step"])
        if key not in positions:
            skipped+=1
            continue
        i=positions[key]
        a=v["desired"]
        assert not protected[i] and int(z["action"][i])==v["initial"]!=a
        observed=float(z["q"][i].max()-z["q"][i,a])
        assert abs(observed-v["gap0"])<2.e-5
        row=table[v["task"]].setdefault((i,a),[0,observed,int(v["single"])])
        assert row[2]==v["single"]
        row[0]+=1
    selected={k:[] for k in METHODS}
    for task,options in sorted(table.items()):
        valid=[x for x,v in options.items() if v[2]]
        if not valid:
            continue
        def frequency(x):
            return -options[x][0],options[x][1],x
        for mode,choice in zip(METHODS,(min(options,key=frequency),min(valid,key=frequency),
                                        min(valid,key=lambda x:(options[x][1],x))),strict=True):
            i,action=choice
            count,margin,good=options[choice]
            selected[mode].append(dict(task=task,index=i,action=action,step=int(z["step"][i]),count=count,gap=margin,verified=good))
    unique={}
    labels={}
    for mode,cases in selected.items():
        key=tuple((p["index"],p["action"])for p in cases)
        assert len(key)>0 and len(set(key))==len(key)
        labels[mode]=unique.setdefault(key,mode)
    net=policy(WEIGHTS[actor]/"weights.pt",device).requires_grad_(False)
    x=z["head"].to(device)
    h=net.head[0](x)
    q=net.head(x)
    a=z["action"].to(device)
    assert torch.equal(q.argmax(1),a)
    idx=torch.where(protected)[0].to(device)
    prior=gap(q[idx],a[idx])
    target=(prior*.5).clamp(min=0.,max=.05)
    assert int(protected.sum())>16000
    spec=dict(choices=selected,arms=labels,excluded=skipped,anchors=len(idx))
    groups={}
    for mode in dict.fromkeys(labels.values()):
        new=selected[mode]
        here=torch.tensor([p["index"] for p in new],device=device)
        take=torch.cat([here,idx])
        groups[mode]=dict(h=h[take],x=x[take][:,COLUMNS],desired=torch.tensor([p["action"]for p in new],device=device),
                          old=a[idx],target=target,layer=net.head[2],full=x[take])
    return spec,groups


def predict(z,p):
    return z["layer"]((z["h"]+z["x"]@p.T).relu())


def loss(z,p):
    q=predict(z,p)
    n=len(z["desired"])
    learn=(MARGIN-gap(q[:n],z["desired"])).relu().square()
    keep=(z["target"]-gap(q[n:],z["old"])).relu().square()
    return learn.mean()+PRESERVE*keep.mean()


def check():
    torch.set_num_threads(1)
    output={}
    logs={}
    for actor in WEIGHTS:
        spec,groups=prepare(actor,"cpu")
        output[actor]=spec
        for mode,z in groups.items():
            p=torch.zeros(128,len(COLUMNS),requires_grad=True)
            v=loss(z,p)
            v.backward()
            assert 0<v and torch.isfinite(p.grad).all() and p.grad.norm()>0
            move=-.0001*p.grad/p.grad.norm()
            assert loss(z,move)<v
            net=policy(WEIGHTS[actor]/"weights.pt","cpu").requires_grad_(False)
            net.head[0].weight[:,COLUMNS]+=move
            delta=(net.head(z["full"])-predict(z,move)).abs().amax()
            assert delta<2.e-5
            logs[actor+mode]=dict(tasks=len(z["desired"]),loss=float(v.detach()),test_error=float(delta))
        print(actor,spec["arms"],len(spec["choices"]["frequent"]),spec["excluded"],flush=True)
    course.register(OUT/"targets.json",output)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),tests=logs))


def evaluate(actor,mode,n,z):
    key=actor+mode
    path=OUT/key/str(n)
    cfg=dict(arm=key,budget=n,registration=digest(OUT/"registration.json"))
    if (path/"summary.json").exists():
        s=head.cached(path,cfg)
    else:
        course.register(path/"config.json",cfg)
        net=policy(WEIGHTS[actor]/"weights.pt","cuda").requires_grad_(False)
        if n:
            p=torch.zeros(128,len(COLUMNS),device="cuda")
            with patch.object(compact,"OUT",OUT):
                value=compact.fit(key,path,[p],lambda d:loss(z,d),LR,n)
            net.head[0].weight[:,COLUMNS]+=p.detach()
            q=net.head(z["full"])
            assert torch.allclose(q,predict(z,p.detach()),atol=2.e-5,rtol=0.)
            m=len(z["desired"])
            before=policy(WEIGHTS[actor]/"weights.pt","cpu")
            count=int((before.head[0].weight!=net.head[0].weight.cpu()).sum())
            assert 0<count<=1152
            course.register(path/"fit.json",dict(loss=value,changed=count,
                selected=int((q[:m].argmax(1)==z["desired"]).sum()),cases=m,
                lost=int((q[m:].argmax(1)!=z["old"]).sum()),anchors=len(q)-m))
        s=head.evaluate(net,path,cfg)
    if not n:
        assert read(path/"dev/rides.json")==read(WEIGHTS[actor]/"dev/rides.json")
    return dict(arm=key,actor=actor,step=n,weights=s["weights"],dev=s["dev"],stage=s["stage"],
                **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")})


def nominate():
    points=[]
    for actor in WEIGHTS:
        ref,groups=prepare(actor,"cuda")
        assert ref==read(OUT/"targets.json")[actor]
        points.append(evaluate(actor,"direct",0,None))
        for n in STEPS:
            for mode,z in groups.items():
                points.append(evaluate(actor,mode,n,z))
    nominees={f"{OUT.name}-{p['arm']}-{p['step']}":p for p in points if p["step"] in (0,32) or p["dev"]>=50}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():
        return
    assert (HERE/PREVIOUS/"complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    with patch.object(window,"COLUMNS",PARAMS["service"]),patch.multiple(head,OUT=OUT,limited=window.limit,diff=window.diff):
        nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        runs=[]
        repeat=[]
        for b in ONLINE:
            for tag,rec in nominees.items():
                runs.append(head.online(tag,rec,b,SEED))
                if TARGET.exists():
                    return
        best=max(runs,key=lambda p:(p["dev"],p["stage"],-p["budget"]))
        if best["dev"]>48:
            actor=nominees[best["origin"]]["actor"]
            for b in ONLINE:
                for tag in dict.fromkeys((f"{OUT.name}-{actor}direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():
                        return
                if b==best["budget"]:
                    break
        course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=runs,repeat=repeat))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        check()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Use --check or no arguments")
