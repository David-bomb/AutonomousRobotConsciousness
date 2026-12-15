"""Влияние локально наблюдаемых F/R. Одинаковая сеть, изменяются только 18 входных столбцов."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

import elite_budget_checkpoint as prep
from frontier_data import FOLDER
import measure
from own_grpo_transfer import transfer
from policy_impl import Navigator
from protocol import HERE, SEED, course,digest,read
import service_diagonal_training as tapes
from service_leaf_training import STEPS,TARGET,inputs,loss,policy
from service_leader43_train import SOURCES
from service_window_profile import OUT as OBS,categories

OUT=HERE/"window-training"
PARENT=SOURCES["long"]
ARMS=("visible","choice","first")
DIRECT="window-direct"
ONLINE=(1024,4096)
COLUMNS=[544+8+7*cell+symbol for cell in range(9) for symbol in (5,6)]


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(PARENT/"weights.pt"),columns=COLUMNS,
              bank=digest(tapes.OUT/"data.json"),diagnostic=digest(OBS/"positive/result.json"),train=digest(FOLDER/"train.json"),
              held=digest(FOLDER/"probe.json"),code={f:digest(HERE/f) for f in ("elite_budget_checkpoint.py","service_diagonal_training.py","service_leaf_training.py",
                 "service_window_profile.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
              arms=ARMS,batch=96,steps=STEPS,lr=.0001,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
              design="Update only weights to 128 units from 18 public F/R tile columns in the current window. Same 644 parents with at least one choice. 80 frozen teacher samples at visible moments and 16 positive commands per batch. Choose family, parent, orientation and time quantile identically. Change eligible times in last 16: visible F/R, a legal move to a station and a nonstation when not currently at a service, first such decision. Standard return-weighted cross entropy over eight actions. Joint sum on native40/d32/d16/earlier and best dev/stage/earlier. Carry each full triplet plus direct parent into pooled GRPO updating only the same columns. Repeat best triplet and direct on new online seed through best result if above 43. Stop on independently verified online dev>=50.")
    course.register(OUT/"registration.json",spec)


def limit(net):
    net.requires_grad_(False)
    matrix=net.head[0].weight
    assert matrix.shape==(128,627)
    matrix.requires_grad_(True)
    def restrict(g):
        m=g.new_zeros(627)
        m[COLUMNS]=1
        return g*m
    matrix.register_hook(restrict)
    return net


def restricted():
    return limit(Navigator())


def state(folder):
    return torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)["state"]


def diff(a,b):
    count=0
    for name,value in a.items():
        w=b[name]
        if name=="head.0.weight":
            changed=(value!=w)
            count=int(changed.sum())
            changed[:,COLUMNS]=False
            assert not changed.any()
        else:assert torch.equal(w,value)
    return count


def groups(raw,ids,bounds):
    native=read(OBS/"positive/result.json")["details"]
    fam={x["task_id"]:x["family"] for x in read(FOLDER/"train.json")["native"]}
    by={}
    times={a:{} for a in ARMS}
    for i,tid in enumerate(ids):
        v=native[tid]
        eligible=sorted(int(j) for j,d in v.items() if d["choice"] and not d["center"])
        if not eligible:continue
        by.setdefault(fam[tid],[]).append(i)
        times["visible"][i]=np.array(sorted(map(int,v)))
        times["choice"][i]=np.array(eligible)
        times["first"][i]=np.array(eligible[:1])
    assert len(by)==10 and len(times["first"])==644
    return [v for k,v in sorted(by.items())],times


def draw(rng,opts,bounds,arm):
    families,times=opts
    f=rng.integers(len(families),size=96)
    q=rng.random(96)
    p=rng.random(96)
    o=rng.integers(8,size=96)
    idx=np.empty(96,dtype=np.int64)
    for i in range(96):
        candidates=families[f[i]]
        parent=candidates[int(q[i]*len(candidates))]
        pool=times["visible" if i<80 else arm][parent]
        idx[i]=bounds[8*parent+o[i]]+pool[int(p[i]*len(pool))]
    return idx


def check():
    torch.set_num_threads(1)
    assert read(PARENT/"dev-native-cpu-replay.json")["weights"]==digest(PARENT/"weights.pt")
    assert read(PARENT/"summary.json")["dev"]==43 and read(PARENT/"summary.json")["stage"]==53
    data,_,ids=tapes.load()
    raw,bounds=data["diagonal"]
    opts=groups(raw,ids,bounds)
    n=0
    for i,values in opts[1]["choice"].items():
        idx=(bounds[i*8+np.arange(8),None]+values[None,:]).ravel()
        info=categories(raw,idx)
        assert info["choice"].all() and not info["center"].any()
        n+=len(idx)
    assert n==5169*8
    rng=[np.random.default_rng(SEED) for a in ARMS]
    maps=set()
    for _ in range(500):
        a,b,c=[draw(g,opts,bounds,k) for k,g in zip(ARMS,rng)]
        codes=[np.searchsorted(bounds[1:],idx,side="right") for idx in (a,b,c)]
        assert all(np.array_equal(a[:80],x[:80]) for x in (b,c))
        assert all(np.array_equal(codes[0],x) for x in codes)
        assert categories(raw,a)["visible"].all()
        assert np.all(c[80:]<=b[80:])
        maps.update(map(int,codes[0]//8))
    assert len(maps)==644
    net=limit(policy(PARENT/"weights.pt","cpu"))
    eligible=np.arange(4096)
    blank=eligible[~categories(raw,eligible)["visible"]][:64]
    assert len(blank)==64
    batch=inputs(raw,blank,"cpu")
    old=net(*batch).detach()
    adam=torch.optim.Adam(net.parameters(),lr=.0001)
    q=net(*inputs(raw,c,"cpu"))
    target=torch.as_tensor(raw["action"][c],dtype=torch.long)
    torch.nn.functional.cross_entropy(q/.25,target).backward()
    adam.step()
    changed=diff(state(PARENT),net.state_dict())
    assert 0<changed<=2304 and torch.equal(old,net(*batch))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),pairs=48000,states=n,
        maps=len(maps),unchanged_blank=len(blank),changed=changed,loss=digest(HERE/"leaf-departures/check.json")))
    print(read(OUT/"check.json"),flush=True)


def nominate(check):
    data,_,ids=tapes.load()
    raw,bounds=data["diagonal"]
    del data
    opts=groups(raw,ids,bounds)
    teacher=policy(PARENT/"weights.pt","cuda")
    data=dict(raw,action=np.arange(int(bounds[-1]),dtype=np.int64))
    held=read(FOLDER/"probe.json")
    def objective(q,positions,w):
        idx=positions.detach().cpu().numpy()
        with torch.no_grad():
            t=(teacher(*inputs(raw,idx[:80],"cuda"))/.25).softmax(1)
            a=torch.as_tensor(raw["action"][idx],device=q.device,dtype=torch.long)
        return loss(q,t,a,w)
    results=[]
    for step in STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(common=check["registration"],arm=arm,check=digest(OUT/"check.json")))
            def sample(rng,options,bounds):
                return draw(rng,options,bounds,arm)
            with patch.object(prep,"Navigator",restricted),patch.object(prep,"OUT",dest),patch.object(prep,"PARENT",PARENT),patch.object(prep,"draw",sample),patch.object(prep,"objective",objective):
                p=prep.train("warm",step,data,opts,bounds,held)
            changed=diff(state(PARENT),state(dest/"models/warm"/str(step)))
            assert 0<changed<=2304
            results.append(dict(arm=arm,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],changed=changed,
                             **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    def scores(b):
        return tuple(sum(p[k] for p in results if p["step"]==b) for k in ("native","d32","d16"))+(-b,)
    joint=max(STEPS,key=scores)
    best=max(results,key=lambda p:(p["dev"],p["stage"],-p["step"]))["step"]
    nominees={DIRECT:dict(step=0,weights=digest(PARENT/"weights.pt"))}
    for b in dict.fromkeys((joint,best)):
        for p in results:
            if p["step"]==b:nominees[f'window-{p["arm"]}-{b}']=p
    course.register(OUT/"nominations.json",dict(points=results,joint=joint,selected_dev=best,nominees=nominees))


def online(tag,p,b,seed):
    donor=OUT/p["arm"]/"models/warm"/str(p["step"]) if p["step"] else PARENT
    assert digest(donor/"weights.pt")==p["weights"]
    old=measure.initialize
    def initialize(origin,selected):
        learner=old(origin,selected)
        assert not learner.optim.state and all(g["weight_decay"]==0 for g in learner.optim.param_groups)
        limit(learner.net)
        return learner
    with patch.object(measure,"initialize",initialize):
        x,=transfer(tag,donor,[b],seed)
    path=HERE/"runs"/f"grpo-g4-{tag}-s{seed}-elite-transfer"/str(b)
    change=diff(state(donor),state(path))
    report=dict(origin=tag,step=p["step"],seed=seed,changed=change,**x)
    course.register(OUT/"online"/f"{tag}-{seed}-{b}.json",report)
    return report


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"family41-refresh/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    if not (OUT/"nominations.json").exists():nominate(check)
    nominees=read(OUT/"nominations.json")["nominees"]
    results=[]
    for b in ONLINE:
        for tag,p in nominees.items():
            results.append(online(tag,p,b,SEED))
            if TARGET.exists():return
    best=max(results,key=lambda q:(q["dev"],q["stage"],-q["budget"]))
    repeat=[]
    if best["dev"]>43:
        step=best["step"] or read(OUT/"nominations.json")["joint"]
        for b in ONLINE:
            for tag,p in nominees.items():
                if p["step"] in (0,step):
                    repeat.append(online(tag,p,b,SEED+1))
                    if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
