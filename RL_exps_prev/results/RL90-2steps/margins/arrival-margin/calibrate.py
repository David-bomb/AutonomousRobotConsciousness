"""Fit action-level correction to measured remaining resources and physical regret before any test."""
from collections import Counter
from hashlib import sha256
from itertools import islice
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import time
import numpy as np
import torch
from torch.nn import functional as F
from banks import HERE,SOURCE,SEED,put,sha
import arrival_policy as pol
from collect import level,prepare,targets,native,Teacher
from maze.environment import Environment,Status
import ctypes as ct

CAL=HERE/"calibration"


def maps():
    with SOURCE.open("rb") as f:return [json.loads(s) for s in islice(f,1800,2500)]


def register():
    bank=maps()
    ids={r["geometry"] for r in bank}
    original=json.loads((HERE/"registration.json").read_bytes())
    assert all(not ids&{r["geometry"] for r in split["maps"]} for split in original["splits"].values())
    put(HERE/"calibration-register.json",dict(interval=[1800,2500],source_sha256=original["source_sha256"],
            geometry_sha256=sha256("\n".join(sorted(ids)).encode()).hexdigest(),
            criteria="One ordinary fuel-strict and one preliminary margin prefix, 0/2/4 move tolerance, full route regret and option count. Calibrate before opening physical pick outcomes.",
            maps=[{k:r[k] for k in ("name","geometry","tier","fuel","health")} for r in bank]))


def collect():
    CAL.mkdir(exist_ok=True)
    native.finish.argtypes=[ct.c_int,ct.c_int,ct.c_int,ct.c_int,np.ctypeslib.ndpointer(np.int16)]
    native.finish.restype=None
    pack=torch.load(HERE/"margin-head.pt",weights_only=True,map_location="cpu")
    net=pol.MarginNet();net.load_state_dict(pack["state"]);net.eval().requires_grad_(False)
    bank=maps();begin=time.monotonic()
    for off in range(0,700,25):
        out=CAL/f"actions-{off:04}.npz"
        record=out.with_suffix(".json")
        if record.is_file():
            assert sha(out)==json.loads(record.read_bytes())["sha256"]
            continue
        xs=[];ys=[];ms=[];orig=[];moves=[]
        for idx in range(off,off+25):
            row=bank[idx];l=level(row);prepare(l);visited=set()
            ref=Teacher(l) if idx%17==0 else None
            for mode in (0,1):
                e=Environment(l,health_period=2);pair=(None,None);acts=bytearray()
                checks=0;states=0
                while e.status is Status.RUNNING and not(e.refuels or e.repairs) and pol.previous.active(e.view) and e.steps<60:
                    v=e.view;pred=pol.predictions(net,v,pair)
                    z,m,sign,_=pred
                    xx,base=pol.cal_features(v,pair,z,m,sign)
                    if (v,pair) not in visited and m.sum()>1:
                        visited.add((v,pair));y=targets(e)
                        length=np.empty((8,5),np.int16)
                        native.finish(e.position[0]+len(l.grid[0])*e.position[1],e.fuel,e.health,e.steps,length)
                        pre=y[:,:,1];post=y[:,:,2].copy()
                        # Terminal B needs no further travel. Preserve its physical feasibility in combined targets.
                        post[:,4]=np.where(pre[:,4]>=0,50,-1)
                        assert np.array_equal(length<9999,pre>=0)
                        full=length.min(1)
                        if ref and e.steps<9:
                            check=ref.scores(e).clip(max=9999)
                            assert np.array_equal(check,full),(row["name"],e.steps,check,full)
                            checks+=int(m.sum())
                        good=full<9999
                        optimum=np.where(good,np.exp(-(full-full.min()).clip(0,120)/4.),0)
                        robust=np.minimum(pre,post)
                        yy=np.stack([good,(pre>=1).any(1),(pre>=2).any(1),(robust>=1).any(1),
                            (robust>=2).any(1),optimum,np.clip(robust.max(1),0,12)/12,
                            np.sqrt((pre>=0).sum(1)/5.)],axis=1)
                        xs.append(xx.astype(np.float16));ms.append(m);ys.append(yy.astype(np.float16));orig.append(base)
                        states+=1
                    a=base if mode==0 else int(pol.adjust(v,pair,pred,[4.2,.13,.50,.18,.52,2]).argmax())
                    pair=(v.fuel_distance,v.repair_distance);acts.append(a);e.step(pol.MOVES[a])
                moves.append(dict(name=row["name"],mode=mode,actions=acts.hex(),states=states,checks=checks,
                                  status=e.status.name,final=[*e.position,e.fuel,e.health],refuels=e.refuels,repairs=e.repairs))
            pol.observation.cache_clear();pol.reference.cache_clear();pol.previous.inputs.cache_clear()
        with out.open("wb") as f:np.savez_compressed(f,x=xs,m=ms,y=ys,own=orig)
        put(record,dict(file=out.name,sha256=sha(out),states=len(xs),routes=moves))
        if off%100==75 or off==0:print("calibration maps",off+25,"states",len(xs),round(time.monotonic()-begin,1),flush=True)


def fit():
    rng=np.random.default_rng(SEED+89);torch.manual_seed(SEED+89)
    torch.use_deterministic_algorithms(True)
    logs=[json.loads(f.read_bytes()) for f in sorted(CAL.glob("actions-*.json"))];assert len(logs)==28
    parts={k:[] for k in ("x","y","m","own")};val=[]
    for data in logs:
        p=CAL/data["file"];assert sha(p)==data["sha256"]
        with np.load(p) as f:
            for k in parts:parts[k].append(f[k])
        for k,route in enumerate(data["routes"]):val.extend([k//2==24]*route["states"])
    x,y,m,own=(np.concatenate(parts[k]) for k in ("x","y","m","own"))
    own=own.astype(np.int64);val=np.asarray(val)
    train=np.flatnonzero(~val);valid=np.flatnonzero(val)
    original=y[np.arange(len(y)),own]
    regret=(y[:,:,5].max(1)-original[:,5])
    missed=(y[:,:,0].max(1)>original[:,0])
    poor=(y[:,:,2].max(1)>original[:,2])
    weight=1.+12*missed+4*poor+2*regret
    prob=weight[train];prob=prob/prob.sum()
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=pol.ActionNet().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.004)
    coeff=torch.tensor([2.,1.,1.,.7,.8,1.7,.6,.6],device=device)
    def calc(ids):
        xx=torch.as_tensor(x[ids].astype(np.float32),device=device)
        yy=torch.as_tensor(y[ids].astype(np.float32),device=device)
        mm=torch.as_tensor(m[ids],device=device);oo=torch.as_tensor(own[ids],device=device)
        z=net(xx,mm,oo)
        return ((F.binary_cross_entropy_with_logits(z,yy,reduction="none")*coeff).mean(-1)[mm]).mean()
    log=[];best=1e8
    for step in range(1,2401):
        ids=rng.choice(train,128,p=prob)
        loss=calc(ids);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
        if step==1200:opt.param_groups[0]["lr"]=.0003
        if step in (1,200,600,1000,1500,2000,2400):
            with torch.inference_mode():
                v=float(np.mean([float(calc(valid[i:i+128])) for i in range(0,len(valid),128)]))
            log.append([step,float(loss.detach()),v])
            if v<best:
                best=v;torch.save(dict(state={k:t.detach().cpu() for k,t in net.state_dict().items()},step=step),HERE/"action-head.pt")
            print("calibrate",step,round(v,5),flush=True)
    put(HERE/"calibration-report.json",dict(n=len(y),train=len(train),validation=len(valid),train_maps=672,validation_maps=28,
            shocks=int(missed.sum()),fragile_baseline=int(poor.sum()),mean_prior_regret=float(regret.mean()),
            reference_shortest_action_checks=sum(r["checks"] for d in logs for r in d["routes"]),shards=[{k:d[k] for k in ("file","sha256","states")} for d in logs],
            weights=sha(HERE/"action-head.pt"),log=log,seed=SEED+89))


if __name__=="__main__":
    torch.set_num_threads(1)
    import sys
    register()
    if "register" not in sys.argv:
        collect();fit()
