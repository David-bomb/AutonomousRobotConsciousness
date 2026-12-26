"""Обучать непосредственно свёртку маскированной памяти на подтверждённых учебных поездках."""
from contextlib import contextmanager
from pathlib import Path
import sys
import torch
import numpy as np
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
import service_window_training as window
from service_head_training import ONLINE,TARGET
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy,inputs
from service_orbit46_raw import OUT as TRIAL,SOURCE
from service_window_returns import target,objective
from repeated_ride_training import PackedGrids
from policy_impl import SYMBOLS

OUT=HERE/"conv46"
ARMS={"unknown":(0,0),"floor":(0,2),"first":(0,None),"last":(2,None)}
STEPS=(32,128,512)
LR=.000025
BETA=8
COLUMNS=list(range(512,544))

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),source=digest(TRIAL/"result.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_orbit46_raw.py","service_orbit46_views.py","repeated_ride_training.py","service_leaf_training.py",
             "service_head_training.py","service_window_returns.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,beta=BETA,columns=COLUMNS,steps=STEPS,batch=96,anchors=92,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Update only a selected part of the actual masked CNN for preparation, never a hand-written input. Compare first convolution incoming ? channel, open floor channel, full first layer, full final layer. 92 frozen soft anchors from 150261 greedy train actions, four first differences with other verified successful tapes. Same minibatch order and single tilted CE. Confirm training gradients through the CNN on actual inputs and check frozen weight tensors. Standard direct GRPO and best per arm on held native40/d32/d16/earlier plus separate best dev/stage/earlier, all with only 32 local CNN feature columns in head trainable. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def load():
    src=read(TRIAL/"result.json")
    assert digest(TRIAL/"registration.json")==src["registration"] and read(TRIAL/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    n=src["counts"]["rows"]
    data={}
    i=0
    for f,h in src["files"].items():
        assert digest(TRIAL/f)==h
        with np.load(TRIAL/f,allow_pickle=False) as t:
            stop=i+len(t["q"])
            for k,v in t.items():
                if k not in data:data[k]=np.empty((n,*v.shape[1:]),dtype=v.dtype)
                data[k][i:stop]=v
            i=stop
    assert i==151922
    data["grids"]=PackedGrids(data.pop("packed"))
    data["labels"]=target(torch.tensor(data["q"]),torch.tensor(data["r"]),BETA)
    pools=(np.flatnonzero(data["won"]),np.flatnonzero(~data["won"]))
    assert [len(x) for x in pools]==[150261,1661] and np.array_equal(data["q"].argmax(1),data["action"])
    return data,pools

def sample(rng,pools):
    return np.r_[rng.choice(pools[0],92),rng.choice(pools[1],4)]

def limit(net,arm):
    net.requires_grad_(False)
    if arm not in ARMS:return net
    depth,channel=ARMS[arm]
    layer=net.layers[depth]
    if channel is None:layer.requires_grad_(True)
    else:
        def restrict(g):
            grad=torch.zeros_like(g)
            grad[:,channel]=g[:,channel]
            return grad
        layer.weight.requires_grad_(True).register_hook(restrict)
    return net

def diff(a,b,arm):
    count=0
    depth,channel=ARMS.get(arm,(-1,None))
    for k,v in a.items():
        w=b[k]
        assert torch.isfinite(w).all()
        changed=(w!=v)
        count+=int(changed.sum())
        if k.startswith(f"layers.{depth}."):
            if channel is None:continue
            if k.endswith(".weight"):changed[:,channel]=False
        assert not changed.any()
    return count

def check():
    torch.set_num_threads(1)
    assert SYMBOLS[0]=="?" and SYMBOLS[2]=="."
    raw,pools=load()
    rng=np.random.default_rng(SEED)
    for _ in range(500):
        idx=sample(rng,pools)
        assert raw["won"][idx[:92]].all() and not raw["won"][idx[92:]].any()
    x=inputs(raw,idx,"cpu")
    assert (x[0]==0).any() and (x[0]==1).any() and (x[0]==3).any()
    labels=raw["labels"][idx]
    assert torch.allclose(labels.sum(1),torch.ones(len(idx)))
    sd=state(SOURCE)
    changed={}
    for arm in ARMS:
        net=limit(policy(SOURCE/"weights.pt","cpu"),arm)
        adam=torch.optim.Adam(net.parameters(),lr=LR)
        q=net(*x)
        assert torch.allclose(q,torch.tensor(raw["q"][idx]),atol=2.e-5)
        objective(q,labels).backward()
        adam.step()
        changed[arm]=diff(sd,net.state_dict(),arm)
        assert changed[arm]>0
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,views=len(raw["q"]),
        matched_draws=500*96,zero_padding=0,unknown=1,open_floor=3))
    print(read(OUT/"check.json"),flush=True)

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",COLUMNS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def train(arm,step,raw,pools):
    folder=OUT/arm/str(step)
    cfg=dict(arm=arm,budget=step,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    net=limit(policy(SOURCE/"weights.pt","cuda"),arm)
    if step:
        adam=torch.optim.Adam(net.parameters(),lr=LR)
        rng=np.random.default_rng(SEED)
        ck=folder.parent/"state.pt"
        n=0
        total=0.
        if ck.exists():
            p=torch.load(ck,map_location="cpu",weights_only=False)
            assert p["registration"]==cfg["registration"] and arm==p["arm"]
            net.load_state_dict(p["net"])
            adam.load_state_dict(p["adam"])
            rng.bit_generator.state=p["rng"]
            n=p["n"]
            total=p["total"]
        assert n<=step
        while n<step:
            idx=sample(rng,pools)
            adam.zero_grad(set_to_none=True)
            L=objective(net(*inputs(raw,idx,"cuda")),raw["labels"][idx].cuda())
            L.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            adam.step()
            n+=1
            total+=float(L.detach())
            if n%128==0 or n==step:
                tmp=ck.with_suffix(".tmp")
                torch.save(dict(net=net.state_dict(),adam=adam.state_dict(),rng=rng.bit_generator.state,n=n,total=total,
                           arm=arm,registration=cfg["registration"]),tmp)
                tmp.replace(ck)
        with torch.no_grad():
            ix=pools[1]
            pred=torch.cat([net(*inputs(raw,ix[j:j+96],"cuda")).argmax(1).cpu() for j in range(0,len(ix),96)]).numpy()
            course.register(folder/"fit.json",dict(loss=total/step,agreed=int((raw["r"][ix,pred]>0).sum())))
    return head.evaluate(net,folder,cfg)

def nominate():
    data,pools=load()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        s=train(arm,step,data,pools)
        folder=OUT/arm/str(step)
        changes=diff(state(SOURCE),state(folder),arm)
        assert not step or changes>0
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'conv46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"conf46/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with restrict():
        nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(head.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>46:
            for b in ONLINE:
                for tag in dict.fromkeys(("conv46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
