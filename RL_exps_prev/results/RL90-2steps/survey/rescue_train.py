"""Branch from genuine training failures, stop at the exit, and distill minimal successful repairs."""
import argparse
from copy import copy
from hashlib import sha256
from importlib import import_module
import json
import numpy as np
import torch
from torch.nn import functional as F
from rescue_model import HERE,MOVES,reference,features,Rescue
from policy import ROOT
from search import late_fields
from maze.environment import Environment,Status
from maze.grid import destination
from maze.levels import Level
teacher=import_module("results.RL-2steps.shared.teacher")

def clone(env):
    branch=copy(env);branch._memory=copy(env._memory)
    return branch

def one(row,folder):
    level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
    sink=folder/(row["name"]+".npz");ledger=sink.with_suffix(".json")
    if sink.exists() and ledger.exists():return
    oracle=teacher.Teacher(level);logs=[];records={};used=0
    def mark(v,pair,a,credit):
        key=(v,pair)
        if key not in records:records[key]=np.full(8,-1.,dtype=np.float32)
        records[key][a]=max(records[key][a],credit)
    def rollout(env,pair,trail,edits):
        nonlocal used
        used+=1
        failure=None;guards=[]
        while env.status==Status.RUNNING:
            v=env.view;q=late_fields(v)
            if q is None:
                a=int(reference(v,pair)[0].argmax())
                if failure is None and sum(destination(v.window,(1,1),m) is not None for m in MOVES)>1:
                    real=oracle.scores(env)
                    dead=[i for i,m in enumerate(MOVES) if destination(v.window,(1,1),m) is not None and real[i]>=teacher.INF]
                    viable=np.flatnonzero(real<teacher.INF)
                    if dead and len(viable):
                        if a in dead:failure=(clone(env),pair,trail.copy(),a,viable,real,dead)
                        else:guards.append((v,pair,a,dead))
            else:a=int(q.argmax())
            trail.append(a);pair=(v.fuel_distance,v.repair_distance);env.step(MOVES[a])
        win=env.status==Status.SUCCESS
        logs.append(dict(edits=edits,outcome=env.status.name,steps=env.steps,actions=bytes(trail).hex()))
        if win:
            for v,pr,a,dead in guards[::max(1,len(guards)//6)]:
                mark(v,pr,a,1.)
                for j in dead:mark(v,pr,j,0.)
            return 1.
        if failure is None:return 0.
        start,previous,prefix,wrong,viable,real,dead=failure;v=start.view
        for j in dead:mark(v,previous,j,0.)
        if len(edits)>=3 or used>=16:return 0.
        base=reference(v,previous)[0]
        alternatives=sorted(viable,key=lambda a:(real[a],-base[a]))
        best=0.
        for a in alternatives[:3]:
            if used>=16:break
            branch=clone(start);branch.step(MOVES[a]);pr=(v.fuel_distance,v.repair_distance)
            reward=rollout(branch,pr,[*prefix,int(a)],[*edits,[len(prefix),int(a)]])
            if reward>0:mark(v,previous,a,reward)
            best=max(best,reward)
        return .75*best
    reward=rollout(Environment(level,health_period=2),(None,None),[],[])
    xs=[];ms=[];ys=[]
    for (v,pair),y in records.items():
        if y.max()<=0 or not (y==0).any():continue
        x,m=features(v,pair);xs.append(x.astype("f2"));ms.append(m);ys.append(y)
    data=dict(id=row["name"],geometry=row["geometry"],baseline=logs[0]["outcome"],actual_best=reward,
              examples=len(xs),trajectories=logs)
    ledger.write_text(json.dumps(data,separators=(",",":")),encoding="utf8")
    np.savez_compressed(sink,x=xs,m=ms,y=ys)

def collect(args):
    source=ROOT/"results/E-0016/sequence/spatial/large.jsonl";raw=source.read_bytes().splitlines()
    assert 9800<=args.start and args.start+args.maps<=len(raw)
    rows=[json.loads(x) for x in raw[args.start:args.start+args.maps]]
    folder=HERE/"rescue-data"/f"{args.start}-{args.maps}";folder.mkdir(parents=True,exist_ok=True)
    plan=dict(indices=[args.start,args.start+args.maps],geometry=[r["geometry"] for r in rows],
              ancestor="path-pilot/v2",max_edits=3,max_trips=16,credit_per_edit=.75)
    planpath=folder/"registration.json"
    if planpath.exists():assert json.loads(planpath.read_bytes())==plan
    else:planpath.write_text(json.dumps(plan,indent=2),encoding="utf8")
    results=[]
    for i,r in enumerate(rows):
        one(r,folder);results.append(json.loads((folder/(r["name"]+".json")).read_bytes()))
        if (i+1)%25==0:print("maps",i+1,"rescued",sum(z["baseline"]!="SUCCESS" and z["actual_best"]>0 for z in results),"examples",sum(z["examples"] for z in results),flush=True)
    summary=dict(maps=len(results),baseline=sum(z["baseline"]=="SUCCESS" for z in results),
                 rescued=sum(z["baseline"]!="SUCCESS" and z["actual_best"]>0 for z in results),
                 actual_trips=sum(len(z["trajectories"]) for z in results),examples=sum(z["examples"] for z in results))
    (folder/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8");print(summary)

def fit(args):
    folder=HERE/"rescue-data"/f"{args.start}-{args.maps}"
    xs=[];ms=[];ys=[]
    for p in sorted(folder.glob("*.npz")):
        with np.load(p) as v:
            if len(v["x"]):xs.append(v["x"]);ms.append(v["m"]);ys.append(v["y"])
    x=torch.from_numpy(np.concatenate(xs)).float();m=torch.from_numpy(np.concatenate(ms)).bool()
    y=torch.from_numpy(np.concatenate(ys)).float()
    torch.manual_seed(28719);torch.set_num_threads(1);n=Rescue(x.shape[-1])
    opt=torch.optim.AdamW(n.parameters(),lr=.0005,weight_decay=.015)
    ref=x[:,:,0].masked_fill(~m,-1.e4).argmax(1)
    error=torch.where(y.gather(1,ref[:,None]).squeeze(1)==0)[0]
    for i in range(args.steps):
        idx=torch.cat([torch.randint(len(x),(62,)),error[torch.randint(len(error),(34,))]])
        z=n(x[idx],m[idx]);labels=y[idx];valid=labels>=0
        binary=F.binary_cross_entropy_with_logits(z[valid],labels[valid])
        learn=(z+x[idx,:,0]).masked_fill(~valid,-1.e4).log_softmax(1)
        pos=labels.clamp_min(0);pair=-(pos*learn).sum(1)/pos.sum(1)
        loss=binary+.4*pair.mean()+.03*z[m[idx]].square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    target=HERE/args.output
    torch.save(dict(dim=x.shape[-1],state=n.state_dict()),target)
    target.with_suffix(".json").write_text(json.dumps(dict(data=folder.name,examples=len(x),
        ancestry_errors=len(error),steps=args.steps,sha256=sha256(target.read_bytes()).hexdigest()),indent=2),encoding="utf8")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["collect","fit"])
    p.add_argument("--start",type=int,default=9800);p.add_argument("--maps",type=int,default=400)
    p.add_argument("--steps",type=int,default=600);p.add_argument("--output",default="rescue.pt")
    args=p.parse_args();globals()[args.action](args)
