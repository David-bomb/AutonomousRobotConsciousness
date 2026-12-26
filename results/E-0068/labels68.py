"""Privileged labels only on the assigned T01 train subset."""
import copy,hashlib,importlib.util
from pathlib import Path
import numpy as np
from common68 import BlindView,HERE,MOVES,Policy,ROOT,Status,channels,make,mixture,model,sha,summary
spec=importlib.util.spec_from_file_location("e68_training_oracle",ROOT/"results/E-0052/oracle52.py")
teacher=importlib.util.module_from_spec(spec);spec.loader.exec_module(teacher)
Oracle=teacher.Oracle


def observation_labels(inverse,v,start,kind,age,t):
    result=dict(t=t,reason=inverse["reason"],true_start=list(start),true_kind=kind,true_age=age,position=list(v.position))
    if inverse["reason"]!="ok":return result
    opts=inverse["candidates"];points=[o["s"] for o in opts];weights=inverse["weights"]
    result.update(reset=v.last_move is None,starts=len(points),nodes=inverse["nodes"],core=inverse["core"],
        broad=inverse["broad"],inside_start=start in points,inside_type=kind in inverse["broad"],
        start_top=list(points[int(np.argmax(weights))]),distance_top=list(inverse["distance_top"]))
    if start in points:result["min_true_start"]=opts[points.index(start)]["length"]
    for arm in ("order","unordered"):
        d,age_hat=mixture(inverse,arm);result[arm]=dict(p=d.tolist(),age=age_hat)
    return result


def collect(job):
    c,out=job;root=make(c);agent=Policy(model());env=copy.copy(root);env.reset();line=[]
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);_,prior,_=agent.raw(v);a=int(prior.argmax());line.append(a);env.step(MOVES[a])
    base=summary(c,env,line);env=copy.copy(root);env.reset()
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(("68002/"+c["name"]).encode()).digest()[:8],"big"))
    n=len(line);ticks=[int(rng.integers(i*n//8,max(i*n//8+1,(i+1)*n//8))) for i in range(8)]
    native=Oracle(env.level.grid,env.level.goal);samples={};evidence={};kind=0;last=None
    for t,a in enumerate(line):
        if t in ticks:
            v=BlindView.observe(env.view);inverse=agent.history(v);route,prior,m=agent.raw(v)
            e=observation_labels(inverse,v,env.level.start,kind,None if last is None else t-last,t)
            opt=np.array(native.options(env.position,env.fuel,env.health,t,env.limit),np.int32)
            live=m&(opt>0);target=np.zeros(8,bool)
            if live.any():target=live&(opt==opt[live].min())
            else:target[a]=True
            arrays=[np.concatenate((route,channels(v,inverse,arm)),1) for arm in ("order","unordered")]
            samples[t]=(*arrays,prior,m,target,opt);evidence[t]=e
        env.step(MOVES[a])
        if env.moved:
            x,y=env.position;symbol=env.level.grid[y][x]
            if symbol in "FR":kind=1+"FR".index(symbol);last=env.steps
    raw=[samples[t] for t in ticks];ev=[evidence[t] for t in ticks]
    dest=Path(out)/(c["name"]+".npz")
    np.savez_compressed(dest,**{k:np.stack(col) for k,col in zip(("order","unordered","prior","legal","target","options"),zip(*raw))})
    assert env.status.name==base["status"]
    for e in ev:
        if e["reason"]=="ok" and not(e["inside_type"] and e["inside_start"] and e["min_true_start"]<=e["t"]):
            raise ValueError(("wide set excluded truth",e))
    return dict(**base,ticks=ticks,labels=ev,sha=sha(dest),accepted=sum(e["reason"]=="ok" for e in ev))
