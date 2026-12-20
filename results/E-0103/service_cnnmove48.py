"""Сравнить обучение маскированной памяти на разных исходах двух действий из одного состояния."""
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
from service_postcredit48_v2 import SOURCE
from service_nativecnn48 import OUT as TRIAL,load as raw_load
from service_lesson48 import PARAMS
from policy_impl import SYMBOLS

OUT=HERE/"cnnmove48"
PREVIOUS="cyclelesson48"
LAYERS={"unknown":(0,0),"last":(2,None),"all":(None,None)}
ARMS={layer+tag:(layer,g)for layer in LAYERS for tag,g in (("native",1),("mixed",2))}
STEPS=(32,128,512)
LR=.000025
COLUMNS=PARAMS["service"]
GAP=.50
SIZES=(16,16,64)
MARGIN=.025
OMEGA=4.

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        source=[digest(TRIAL/str(g)/"result.json")for g in (0,1)],
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_nativecnn48.py","service_postcredit48_v2.py","repeated_ride_training.py","service_leaf_training.py",
             "service_head_training.py","service_lesson48.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,margin=MARGIN,gap=GAP,protect=OMEGA,columns=COLUMNS,steps=STEPS,batch=SIZES,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="From 144 learn only unknown-cell channel of first convolution, full last conv or all CNN weights. Compare original native to alternating original and actual 90-degree trajectories of the same network. Same seed and 96 pairs per update. Uniform parents first, then uniform example. 16 successful substitutions for a previous failure with gap<=0.50, 16 harmful substitutions on winners within the same gap, 64 original winners against their runner-up. One squared margin objective. Evaluate both orientations on training pairs for compatibility. No use of private or validation information in fitting. Choose by native40/d32/d16/earlier or best dev/stage/earlier. Regular service-column GRPO. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def pack(raw):
    q,a,known,r=map(raw.get,("q","action","known","r"))
    won=raw["won"]>0
    valid=known&(q.max(1,keepdims=True)-q<=GAP)
    def group(tag,i,good,bad):
        data=np.stack((i,good,bad,np.full_like(i,tag)),1)
        assert np.all(good!=bad)
        who=raw["index"][i]
        starts=np.flatnonzero(np.r_[True,who[1:]!=who[:-1]])
        assert np.all(who[1:]>=who[:-1])
        lengths=np.diff(np.r_[starts,len(data)])
        assert np.all(lengths>0) and len(starts)==len(np.unique(who))
        return data,starts,lengths
    i,j=np.where(valid&(~won[:,None])&(r>0))
    positive=group(0,i,j,a[i])
    i,j=np.where(valid&won[:,None]&(r==0))
    negative=group(1,i,a[i],j)
    i=np.where(won)[0]
    runner=np.argsort(-q[i],axis=1,kind="stable")[:,1]
    anchor=group(2,i,a[i],runner)
    assert np.all(known[i,runner])
    return positive,negative,anchor

def load():
    data=[raw_load(g)for g in (0,1)]
    pairs=[pack(raw)for raw in data]
    assert [len(g[0]) for g in pairs[0]]==[567,1047,19039]
    assert [len(g[1]) for g in pairs[0]]==[215,250,373]
    return data,pairs

def sample(rng,groups):
    selected=[]
    for n,(data,start,size) in zip(SIZES,groups,strict=True):
        parent=rng.integers(len(start),size=n)
        idx=start[parent]+rng.integers(size[parent])
        selected.append(data[idx])
    return np.concatenate(selected)

def objective(q,raw,tags):
    i,good,bad,tag=tags.T
    gap=np.abs(raw["q"][i,good]-raw["q"][i,bad])
    diff=torch.as_tensor(np.stack([good,bad],1),device=q.device,dtype=torch.long)
    actual=q.gather(1,diff)
    need=torch.as_tensor(np.where(tag==0,MARGIN,np.maximum(.002,.9*gap)),device=q.device,dtype=q.dtype)
    scale=torch.as_tensor(np.where(tag==0,1.,OMEGA)/(gap+MARGIN),device=q.device,dtype=q.dtype)
    return ((need-actual[:,0]+actual[:,1]).relu().square()*scale).mean()

@torch.no_grad()
def review(net,data,pairs):
    results=[]
    for raw,groups in zip(data,pairs,strict=True):
        counts=[]
        for cases,_,_ in groups[:2]:
            wins=0
            greedy=0
            for j in range(0,len(cases),96):
                i,good,bad,_=cases[j:j+96].T
                q=net(*inputs(raw,i,"cuda")).cpu().numpy()
                wins+=int((q[np.arange(len(i)),good]>q[np.arange(len(i)),bad]).sum())
                greedy+=int((q.argmax(1)==good).sum())
            counts.append(dict(n=len(cases),ordered=wins,greedy=greedy))
        results.append(counts)
    return results

def limit(net,arm):
    net.requires_grad_(False)
    if arm not in ARMS:return net
    if ARMS[arm][0]=='all':
        net.layers.requires_grad_(True)
        return net
    depth,channel=LAYERS[ARMS[arm][0]]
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
    layer=ARMS.get(arm,('direct',False))[0]
    depth,channel=LAYERS.get(layer,(-1,None))
    for k,v in a.items():
        w=b[k]
        assert torch.isfinite(w).all()
        changed=(w!=v)
        count+=int(changed.sum())
        if layer=="all" and k.startswith("layers."):continue
        if k.startswith(f"layers.{depth}."):
            if channel is None:continue
            if k.endswith(".weight"):changed[:,channel]=False
        assert not changed.any()
    return count

def check():
    torch.set_num_threads(1)
    assert SYMBOLS[0]=="?"and SYMBOLS[2]=="."
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    data,pairs=load()
    totals=[]
    for raw,groups in zip(data,pairs,strict=True):
        totals.append([(len(d),len(b))for d,b,_ in groups])
        rng=np.random.default_rng(SEED)
        for t in range(64):
            samples=sample(rng,groups)
            i,good,bad,kind=samples.T
            assert np.array_equal(np.bincount(kind),SIZES)
            assert np.array_equal(raw["action"][i],np.where(kind==0,bad,good))
            assert np.all(raw["known"][i,np.where(kind==0,good,bad)])
            assert np.array_equal(raw["won"][i]>0,kind!=0)
            assert (raw["r"][i[:16],good[:16]]>0).all()and not raw["r"][i[16:32],bad[16:32]].any()
    checks={}
    reference=state(SOURCE)
    for arm,(_,g) in ARMS.items():
        raw=data[g-1]
        tags=sample(np.random.default_rng(SEED),pairs[g-1])
        net=limit(policy(SOURCE/"weights.pt","cpu"),arm)
        x=inputs(raw,tags[:,0],"cpu")
        assert all((x[0]==k).any() for k in (0,1,3))
        q=net(*x)
        assert torch.allclose(q,torch.from_numpy(raw["q"][tags[:,0]]),rtol=0.,atol=2.e-5)
        q.retain_grad()
        adam=torch.optim.Adam(net.parameters(),lr=LR)
        objective_value=objective(q,raw,tags)
        assert objective_value>0
        objective_value.backward()
        assert (q.grad[torch.arange(16),tags[:16,1]]<0).all() and (q.grad[torch.arange(16),tags[:16,2]]>0).all()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        adam.step()
        changed=diff(reference,net.state_dict(),arm)
        assert changed>0
        checks[arm]=dict(changed=changed,loss=float(objective_value.detach()))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=checks,examples_parents=totals,gradient=True,zero_padding=0,unknown=1,open_floor=3))
    print(read(OUT/"check.json"),flush=True)

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",COLUMNS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def train(arm,step,data,pairs):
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
            g=n%ARMS[arm][1]
            raw=data[g]
            tags=sample(rng,pairs[g])
            adam.zero_grad(set_to_none=True)
            L=objective(net(*inputs(raw,tags[:,0],"cuda")),raw,tags)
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
        course.register(folder/"fit.json",dict(loss=total/step,measured=review(net,data,pairs),updates=step))
    s=head.evaluate(net,folder,cfg)
    if not step:assert read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
    return s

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
    nominees={f'cnnmove48-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/PREVIOUS/"complete.json").exists() and torch.cuda.is_available()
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
        if best["dev"]>48:
            for b in ONLINE:
                for tag in dict.fromkeys(("cnnmove48-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
