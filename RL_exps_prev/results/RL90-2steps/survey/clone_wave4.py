"""Distill the registered wave 4 early policy from its own physical training-state distribution."""
from hashlib import sha256
import argparse
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from goal_model import HERE,observed_input
from directional import rotate,action_map
from fit_spatial import SOURCE
from vector_policy import ActorCritic
sys.path.insert(0,str(HERE.parent/"fuelreturn"))
from runtime import env_for,Status,MOVES,early_score,late
from fuel_policy import load
from maze.grid import destination

OUT=HERE/"wave4-demonstrations"


def collect(start,count):
    raw=SOURCE.read_bytes().splitlines()
    assert 0<=start and start+count<=8000
    OUT.mkdir(exist_ok=True);controller=load();stats=[0,0]
    plan=OUT/f"range-{start}-{count}.json"
    spec=dict(start=start,count=count,source="E-0016/sequence/spatial/large.jsonl",
              wave4=sha256((HERE.parent/"fuelreturn/weights.json").read_bytes()).hexdigest())
    if plan.exists():assert json.loads(plan.read_bytes())==spec
    else:plan.write_text(json.dumps(spec))
    for ix,blob in enumerate(raw[start:start+count],start):
        r=json.loads(blob);dst=OUT/f"{ix:05}.npz"
        if dst.exists():continue
        xs=[];ys=[];masks=[];actions=[];env=env_for(r);pair=(None,None);stop="RUNNING"
        while env.status==Status.RUNNING:
            v=env.view;tail=late().decide(v,pair)
            if tail is not None:
                stop="LATE";break
            q=controller.adjust(v,pair,early_score(v,pair),False)
            mask=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
            a=int(q.argmax());assert mask[a]
            obs,perm=observed_input(v,pair)
            cm=np.empty(8,dtype=bool);cm[perm]=mask
            label=np.zeros(8,np.float32)
            # Some route witnesses have a very large gap; keep their preferred physical action.
            centered=q[mask]-q[mask].max()
            label[perm[mask]]=(centered/max(.16,min(.9,float(q[mask].std())))).clip(-8,0)
            if mask.sum()>1:
                xs.append(obs[0].copy());ys.append(label);masks.append(cm)
            actions.append(a);pair=v.fuel_distance,v.repair_distance;env.step(MOVES[a])
        if env.status!=Status.RUNNING:stop=env.status.name
        np.savez_compressed(dst,x=xs,q=ys,m=masks,actions=np.array(actions,np.uint8),geometry=r["geometry"],stop=stop)
        stats[0]+=1;stats[1]+=len(xs)
        if (ix-start+1)%100==0:print(ix+1,stats,flush=True)


def fit(steps):
    train=[[],[],[]];val=[[],[],[]]
    for p in sorted(OUT.glob("*.npz")):
        group=val if int(p.stem)%13==0 else train
        with np.load(p) as z:
            if len(z["x"]):
                for dst,key in zip(group,("x","q","m")):dst.append(z[key])
    (x,y,m),(xv,yv,mv)=[tuple(np.concatenate(a) for a in group) for group in (train,val)]
    torch.manual_seed(112427);torch.set_num_threads(1);rng=np.random.default_rng(112427)
    device="cuda" if torch.cuda.is_available() else "cpu";net=ActorCritic().to(device)
    net.load_state_dict(torch.load(HERE/"vector-actor.pt",weights_only=True,map_location=device))
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.008)
    high=np.flatnonzero(m.sum(1)>2);history=[];best=0
    for i in range(steps):
        ids=np.r_[rng.integers(len(x),size=80),rng.choice(high,56)];t=int(rng.integers(8))
        img=rotate(torch.from_numpy(x[ids]).to(device),t);target=torch.from_numpy(y[ids]).to(device)
        mask=torch.from_numpy(m[ids]).to(device);q=net(img)[0][:,action_map(t)]
        q=q.masked_fill(~mask,-1.e7);target=target.masked_fill(~mask,-1.e7)
        loss=F.cross_entropy(q,target.argmax(1))-.45*(target.softmax(1)*q.log_softmax(1)).sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if i in (int(.65*steps),int(.9*steps)):
            for g in opt.param_groups:g["lr"]*=.4
        if (i+1)%250==0 or i+1==steps:
            hits=[]
            with torch.inference_mode():
                for batch in np.array_split(np.arange(len(xv)),max(1,(len(xv)+127)//128)):
                    raw=net(torch.from_numpy(xv[batch]).to(device))[0].cpu().numpy()
                    pred=np.where(mv[batch],raw,-1.e7).argmax(1)
                    hits.extend((yv[batch,np.asarray(pred)]==0).tolist())
            accuracy=float(np.mean(hits));history.append([i+1,accuracy]);print(history[-1],flush=True)
            if accuracy>best:
                best=accuracy;torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},HERE/"clone-wave4.pt")
    (HERE/"clone-wave4.json").write_text(json.dumps(dict(train=len(x),validation=len(xv),metrics=history,
        sha256=sha256((HERE/"clone-wave4.pt").read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("action",choices=["collect","fit"])
    ap.add_argument("--start",type=int,default=0);ap.add_argument("--count",type=int,default=2000)
    ap.add_argument("--steps",type=int,default=2500);a=ap.parse_args()
    if a.action=="collect":collect(a.start,a.count)
    else:fit(a.steps)
