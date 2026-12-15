"""На одинаковых исходных картах различить вероятность всей ленты и вероятность первой достаточной замены."""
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
from service_leaf_training import policy
from service_all46_views import OUT as PROOF,TRIAL,RUNS,SOURCE
from service_memory46_training import load as cached,TRIAL as CACHE
from service_tiers46 import COLUMNS
from service_tape46 import objective as complete

OUT=HERE/"prefix46"
ARMS={"tape10":("tape",.01),"tape25":("tape",.025),"lead10":("prefix",.01),"lead25":("prefix",.025)}
STEPS=(16,64,256)
LR=.000025
ONLINE_COLS=list(range(512,544))

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),columns=COLUMNS,online_columns=ONLINE_COLS,
        original=digest(CACHE/"result.json"),verified=digest(PROOF/"result.json"),first=digest(RUNS/"native/result.json"),one=digest(TRIAL/"result.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_tiers46.py","service_tape46.py","service_all46.py","service_all46_views.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Same 960 native train parents in every arm. Include every positive from the full sweep of 23717 states on native failed trajectories, seven alternatives each. Retain the 361 successful originals by probability of every command. For each new win compare probability of every command with probability of agreeing up to the substitute move inclusive, credited with measured return of frozen continuation. Both objectives are computed offline, no actual policy switching in evaluation. Same 38 head input columns. Standard online GRPO, only 32 local CNN columns. Direct, highest held native40/d32/d16/earlier per arm and separate best dev/stage/earlier. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def load():
    src=read(TRIAL/"result.json")
    data=read(PROOF/"result.json")
    assert data["upstream"]==digest(TRIAL/"result.json")
    for d,info in [(TRIAL,src),(PROOF,data)]:
        reg=read(d/"registration.json")
        assert digest(d/"registration.json")==info["registration"] and reg["actor"]==digest(SOURCE/"weights.pt")
        assert reg["train"]==digest(FOLDER/"train.json")
    assert digest(TRIAL/"returns.npy")==src["data"]
    rows=read(FOLDER/"train.json")["native"]
    orig={}
    for f,h in read(RUNS/"native/result.json")["files"].items():
        assert digest(RUNS/"native"/f)==h
        for t in read(RUNS/"native"/f):orig[t["name"]]=t
    z=cached()
    win=z["won"]>0
    x=[z["head"][win]]
    a=[z["action"][win]]
    lengths=[]
    rewards=[]
    cuts=[]
    for i,row in enumerate(rows):
        t=orig[row["name"]]
        if t["success"]:
            lengths.append(t["steps"])
            cuts.append(t["steps"])
            rewards.append(t["actual_return"])
    assert len(lengths)==361 and sum(lengths)==18723
    assert torch.equal(z["step"][win].eq(0).nonzero().flatten(),torch.tensor(np.cumsum(lengths)-lengths))
    for f,h in data["files"].items():
        assert digest(PROOF/f)==h
        with np.load(PROOF/f,allow_pickle=False) as t:
            i=int(Path(f).stem)
            assert not orig[rows[i]["name"]]["success"]
            assert str(t["source"])==src["files"][f"{i:04d}.json.gz"]
            x.append(torch.from_numpy(t["head"][t["index"]]))
            a.append(torch.from_numpy(t["actions"]))
            lengths.extend(t["lengths"].tolist())
            rewards.extend(t["rewards"].tolist())
            cuts.extend((t["positions"]+1).tolist())
    assert len(lengths)==361+src["counts"]["wins"]
    bounds=torch.tensor(np.r_[0,np.cumsum(lengths)])
    x,a=torch.cat(x),torch.cat(a).long()
    assert len(x)==len(a)==int(bounds[-1])
    end=bounds[:-1]+torch.tensor(cuts)
    assert (end<=bounds[1:]).all()
    return x,a,bounds,torch.tensor(rewards,dtype=torch.float64),end

def objective(q,a,steps,ret,end,arm):
    mode,temp=ARMS[arm]
    if mode=="tape":
        return complete(q,a,steps,ret,None,temp)*8
    logp=(q/temp).log_softmax(1).gather(1,a[:,None])[:,0]
    total=torch.cat((logp.new_zeros(1,dtype=torch.float64),logp.cumsum(0,dtype=torch.float64)))
    return -((total[end]-total[steps[:-1]]).exp()*ret).sum()/960

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def check():
    torch.set_num_threads(1)
    x,a,steps,ret,end=load()
    initial={}
    with patch.object(window,"COLUMNS",COLUMNS):
        net=window.limit(policy(SOURCE/"weights.pt","cpu"))
        with torch.no_grad():q=torch.cat([net.head(t) for t in x.split(4096)])
        assert torch.equal(torch.where(q.argmax(1)!=a)[0],end[361:]-1)
        for arm in ARMS:initial[arm]=float(objective(q,a,steps,ret,end,arm))
        for t in ("10","25"):assert -1<=initial["lead"+t]<=initial["tape"+t]<0
        opt=torch.optim.Adam(net.parameters(),lr=LR)
        objective(net.head(x),a,steps,ret,end,"lead25").backward()
        opt.step()
        changed=window.diff(state(SOURCE),net.state_dict())
        assert 0<changed<=4864
    gen=torch.Generator().manual_seed(SEED)
    scores=torch.randn(7,8,generator=gen,dtype=torch.float64)*.01
    scores.requires_grad_(True)
    boundaries=torch.tensor([0,2,6,7])
    cut=torch.tensor([2,4,7])
    sample=a[:7]
    for arm in ARMS:
        def fun(v):return objective(v,sample,boundaries,ret[:3],cut,arm)
        assert torch.autograd.gradcheck(fun,(scores,))
        mode,temp=ARMS[arm]
        pr=(scores/temp).softmax(1)[torch.arange(7),sample]
        ends=cut if mode=="prefix" else boundaries[1:]
        exact=-sum(pr[j:k].prod()*ret[i] for i,(j,k) in enumerate(zip(boundaries,ends)))/960
        assert torch.allclose(exact,fun(scores),atol=1.e-14)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,views=len(x),
        tapes=len(ret),direct_product=True,gradcheck=True,initial_loss=initial))
    print(read(OUT/"check.json"),flush=True)

def train(arm,step,inputs):
    folder=OUT/arm/str(step)
    cfg=dict(arm=arm,budget=step,registration=digest(OUT/"registration.json"))
    course.register(folder/"config.json",cfg)
    if (folder/"summary.json").exists():return read(folder/"summary.json")
    net=window.limit(policy(SOURCE/"weights.pt","cuda"))
    if step:
        adam=torch.optim.Adam(net.parameters(),lr=LR)
        x,a,bounds,ret,group=inputs
        ck=folder.parent/"state.pt"
        n=0
        total=0.
        if ck.exists():
            p=torch.load(ck,map_location="cpu",weights_only=False)
            assert p["registration"]==cfg["registration"] and arm==p["arm"]
            net.load_state_dict(p["net"])
            adam.load_state_dict(p["adam"])
            n=p["n"]
            total=p["total"]
        assert n<=step
        while n<step:
            adam.zero_grad(set_to_none=True)
            L=objective(net.head(x),a,bounds,ret,group,arm)
            L.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            adam.step()
            n+=1
            total+=float(L.detach())
            if n%128==0 or n==step:
                tmp=ck.with_suffix(".tmp")
                torch.save(dict(net=net.state_dict(),adam=adam.state_dict(),n=n,total=total,
                           arm=arm,registration=cfg["registration"]),tmp)
                tmp.replace(ck)
        with torch.no_grad():
            q=net.head(x)
            mistakes=(q.argmax(1)!=a).long()
            mismatch=torch.cat((mistakes.new_zeros(1),mistakes.cumsum(0)))[bounds].diff()
            course.register(folder/"fit.json",dict(mean_loss=total/step,expected=float(-objective(q,a,bounds,ret,group,"tape25")),
                gained=int((mismatch[361:]==0).sum()),lost=int((mismatch[:361]>0).sum()),changed_commands=int(mistakes[:18723].sum())))
    return head.evaluate(net,folder,cfg)

def nominate():
    data=tuple(t.cuda() for t in load())
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        with patch.object(window,"COLUMNS",COLUMNS):
            s=train(arm,step,data)
            folder=OUT/arm/str(step)
            changes=window.diff(state(SOURCE),state(folder))
        assert not step or changes>0
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'prefix46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"tape46/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with restrict():
        if not (OUT/"nominations.json").exists():nominate()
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
                for tag in dict.fromkeys(("prefix46-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
