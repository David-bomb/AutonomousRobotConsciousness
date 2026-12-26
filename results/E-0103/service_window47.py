"""Сравнить ранние шаги и температуру удачной поправки к признакам в окне 3×3."""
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
from service_prefix46 import cached,TRIAL,RUNS,CACHE,SOURCE
from policy_impl import MOVES

OUT=HERE/"window47"
TYPES={"goal":2,"wall":5,"fuel":5,"repair":5,"turn":5}
TEMPS={"t010":.010,"t025":.025,"t050":.050,"t100":.100}
SETS={k:["wall","fuel","repair"] for k in TEMPS}
ARMS={k:15 for k in SETS}
STEPS=(8,16,24,32)
PRIOR=HERE/"azimuth46"/"window"/"16"
LR=.001
TEMP=.025
ONLINE_COLS=list(range(512,544))
SITES=[4+m.value[0]+3*m.value[1] for m in MOVES]
COLUMNS=[546,547]+[552+i*7+c for c in (1,5,6) for i in SITES]+list(range(615,623))

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),columns=COLUMNS,online_columns=ONLINE_COLS,
        original=digest(CACHE/"result.json"),first=digest(RUNS/"native/result.json"),one=digest(TRIAL/"result.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_memory46_training.py","service_prefix46.py","service_all46.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,terms=SETS,steps=STEPS,lr=LR,prepare_temperatures=TEMPS,replicate=digest(PRIOR/"weights.pt"),source_code=digest(HERE/"service_azimuth46.py"),T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Reproduce 133 window arm from 46 at T=.025 step 16, and vary temperature of the offline objective for 15 coefficients on relative directions of walls, F and R. Use the same input set, Adam, seed, starts and fold into the ordinary network before evaluation. No other groups trained in preparation. No external weights at inference. Optimize exact prefix objective of 131 on all initial train actions up to first repeated observation. Merge learned coefficients into original weights before any evaluation. No extra inference logic or inputs. Standard online GRPO with only 32 local CNN columns. Direct, exact 16-step control, highest held native40/d32/d16/earlier per arm and best dev/stage/earlier for each temperature. Repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")

    course.register(OUT/"registration.json",spec)

def load():
    src=read(TRIAL/"result.json")
    assert digest(TRIAL/"registration.json")==src["registration"] and read(TRIAL/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    assert digest(TRIAL/"returns.npy")==src["data"]
    rows=read(FOLDER/"train.json")["native"]
    orig={}
    for f,h in read(RUNS/"native/result.json")["files"].items():
        assert digest(RUNS/"native"/f)==h
        for t in read(RUNS/"native"/f):orig[t["name"]]=t
    z=cached()
    i,action=z["index"],z["action"]
    beginnings=torch.where(z["step"]==0)[0]
    assert torch.equal(i[beginnings],torch.arange(960))
    r=torch.tensor(np.load(TRIAL/"returns.npy",allow_pickle=False))
    assert int((r>0).sum())==3477 and not r[z["won"]>0].any()
    end=torch.cat([beginnings[1:]-1,torch.tensor([len(i)-1])])
    assert torch.equal(z["step"],torch.arange(len(i))-beginnings[i])
    w=torch.tensor([orig[row["name"]]["actual_return"] for row in rows])
    assert int((w>0).sum())==361 and not (r.gather(1,action[:,None])>0).any()
    r[end,action[end]]=w
    return z,(action,beginnings[i],r)

def design(arm):
    vectors=torch.tensor([m.value for m in MOVES],dtype=torch.float64)
    unit=torch.nn.functional.normalize(vectors,dim=1)
    angle=((unit@unit.T).clamp(-1,1).acos()*4/torch.pi).round().long()
    radial=torch.nn.functional.one_hot(angle,num_classes=5).float()
    result=torch.zeros(8,len(COLUMNS),ARMS[arm])
    pos=0
    for name in SETS[arm]:
        width=TYPES[name]
        if name=="goal":
            result[:4,:2,pos]=unit[:4]
            result[4:,:2,pos+1]=unit[4:]
        else:
            start=2+8*(list(TYPES).index(name)-1)
            result[:,start:start+8,pos:pos+width]=radial
        pos+=width
    return result

def delta_from(project,design,gain):
    return project@(design@gain)

@torch.no_grad()
def basis(net,x):
    h=net.head[0](x)
    post=x[:,623]==0
    freq=(h[post]>0).double().mean(0)
    layer=net.head[2].weight.double()*freq[None,:]
    project=torch.linalg.pinv(layer)
    assert torch.allclose(layer@project,torch.eye(8,dtype=torch.float64),atol=1.e-9)
    return h,project.float()

def score(q,action,begin,r,temp=TEMP):
    logs=(q/temp).log_softmax(1)
    selected=logs.gather(1,action[:,None])[:,0]
    total=torch.cat((selected.new_zeros(1,dtype=torch.float64),selected.cumsum(0,dtype=torch.float64)))[:-1]
    prefix=(total-total[begin]).exp()
    return (prefix*(logs.exp()*r).sum(1)).sum()/960

def change(x,h,net,delta):
    return net.head[2]((h+x[:,COLUMNS]@delta.T).relu())

def check():
    torch.set_num_threads(1)
    z,data=load()
    x=z["head"]
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    h,project=basis(net,x)
    assert len(set(COLUMNS))==34 and sorted(SITES)==[0,1,2,3,5,6,7,8]
    checks={}
    for arm,k in ARMS.items():
        idx=design(arm)
        assert torch.linalg.matrix_rank(idx.reshape(-1,k))==k
        gain=torch.zeros(k,requires_grad=True)
        opt=torch.optim.Adam([gain],lr=LR)
        q=change(x,h,net,delta_from(project,idx,gain))
        assert torch.allclose(q,z["q"],atol=2.e-5)
        loss=-score(q,*data,temp=TEMPS[arm])
        assert 0< -float(loss.detach())<1
        loss.backward()
        opt.step()
        delta=delta_from(project,idx,gain.detach())
        copy=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
        copy.head[0].weight[:,COLUMNS]+=delta
        pred=copy.head(x)
        assert torch.allclose(change(x,h,net,delta),pred,atol=1.e-5)
        assert not delta[:,idx.abs().sum((0,2))==0].any()
        with patch.object(window,"COLUMNS",COLUMNS):
            checks[arm]=window.diff(state(SOURCE),copy.state_dict())
        assert 0<checks[arm]<=128*len(COLUMNS)
    gen=torch.Generator().manual_seed(SEED)
    values=torch.randn(5,8,generator=gen,dtype=torch.float64)*TEMP
    values.requires_grad_(True)
    move=torch.tensor([0,2,1,1,5])
    first=torch.tensor([0,0,0,3,3])
    rewards=torch.zeros_like(values)
    rewards[0,1]=1.
    rewards[1,7]=.98
    rewards[2,2]=.87
    rewards[4,5]=1.
    p=(values/TEMP).softmax(1)
    expected=(p[0,1]+p[0,0]*(p[1,7]*.98+p[1,2]*p[2,2]*.87)+p[3,1]*p[4,5])/960
    assert torch.allclose(score(values,move,first,rewards),expected,atol=1.e-14)
    assert torch.autograd.gradcheck(lambda v:score(v,move,first,rewards),(values,))
    ref=read(PRIOR/"dev-native-cpu-replay.json")
    assert ref["dev"]==47 and ref["all_records_equal"] and ref["weights"]==digest(PRIOR/"weights.pt")
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=checks,gradcheck=True,views=len(x),
        initial=float(-loss.detach()),folded=True,all_unselected_columns_unchanged=True))
    print(read(OUT/"check.json"),flush=True)

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def train(arm,step,shared):
    folder=OUT/arm/str(step)
    cfg=dict(arm=arm,budget=step,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    x,h,project,data=shared
    net=policy(SOURCE/"weights.pt","cuda").requires_grad_(False)
    if step:
        idx=design(arm).cuda()
        gain=torch.zeros(ARMS[arm],device="cuda",requires_grad=True)
        opt=torch.optim.Adam([gain],lr=LR)
        ck=folder.parent/"state.pt"
        n=0
        if ck.exists():
            p=torch.load(ck,map_location="cuda",weights_only=False)
            assert p["registration"]==cfg["registration"] and arm==p["arm"]
            with torch.no_grad():gain.copy_(p["gain"])
            opt.load_state_dict(p["adam"])
            n=p["n"]
        assert n<=step
        while n<step:
            opt.zero_grad(set_to_none=True)
            L=-score(change(x,h,net,delta_from(project,idx,gain)),*data)
            L.backward()
            torch.nn.utils.clip_grad_norm_([gain],1.,error_if_nonfinite=True)
            opt.step()
            n+=1
        tmp=ck.with_suffix(".tmp")
        torch.save(dict(gain=gain.detach().cpu(),adam=opt.state_dict(),n=n,arm=arm,registration=cfg["registration"]),tmp)
        tmp.replace(ck)
        with torch.no_grad():
            delta=delta_from(project,idx,gain)
            ref=change(x,h,net,delta)
            net.head[0].weight[:,COLUMNS]+=delta
            pred=net.head(x)
            assert torch.allclose(pred,ref,atol=2.e-5)
            course.register(folder/"fit.json",dict(score=float(score(pred,*data,temp=TEMPS[arm])),coefficients=gain.tolist(),
                saved_changes=int((pred.argmax(1)!=data[0]).sum())))
    return head.evaluate(net,folder,cfg)

def nominate():
    z,data=load()
    x=z["head"]
    h,project=basis(policy(SOURCE/"weights.pt","cpu"),x)
    shared=(x.cuda(),h.cuda(),project.cuda(),tuple(t.cuda() for t in data))
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        s=train(arm,step,shared)
        folder=OUT/arm/str(step)
        with patch.object(window,"COLUMNS",COLUMNS):changes=window.diff(state(SOURCE),state(folder))
        assert not step or changes>0
        if arm=="t025" and step==16:
            ref=state(PRIOR)
            delta=max(float((v-ref[k]).abs().max()) for k,v in state(folder).items())
            course.register(folder/"replication.json",dict(max_abs=delta,exact=delta==0,reference=digest(PRIOR/"weights.pt"),reference_dev=47,new_dev=s["dev"]))
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0],next(p for p in results if p["arm"]=="t025" and p["step"]==16)]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    for arm in ARMS:
        top=max((p for p in results if p["arm"]==arm),key=lambda p:(p["dev"],p["stage"],-p["step"]))
        if top not in picks:picks.append(top)
    nominees={f'window47-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"refresh46-training/complete.json").exists() and torch.cuda.is_available()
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
                for tag in dict.fromkeys(("window47-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
