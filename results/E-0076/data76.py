"""Privileged T01 driver; true resources, starts and service events never enter the actor."""
import copy,hashlib,importlib.util
from pathlib import Path
import numpy as np
from common76 import BlindView,HERE,MOVES,Policy,ROOT,Status,augment,make,model,sha,summary
from inverse76 import action,phase2,predict
spec=importlib.util.spec_from_file_location("e76_train_oracle",ROOT/"results/E-0052/oracle52.py")
teacher=importlib.util.module_from_spec(spec);spec.loader.exec_module(teacher)


def label(v,inv,start,k,vis,t):
    arr,s=inv;width=len(v.memory[0]);a=start[0]+width*start[1]
    result=dict(t=t,phase2=bool(s[0]),true_start=a,true_last=k,true_ever=vis,
        centers=int(s[1]),possible_before=int(s[3]),current=v.position[0]+v.position[1]*width)
    for arm in ("graph","replay"):
        d=predict(inv,arm);idx=d["idx"];full=d["uncertain"]==0
        result[arm]=dict(count=len(idx),unresolved=d["uncertain"],contains=bool((idx==a).any()),
            complete=bool(full),proved_single=bool(arm=="replay" and full and len(idx)==1 and arr[idx[0],2]),
            top=int(idx[d["w"].argmax()]),last=d["last"].tolist(),mandatory=d["mandatory"])
        assert result[arm]["contains"] and not(d["mandatory"]&~vis)
    return result


def collect(job):
    c,out=job;agent=Policy(model());origin=make(c);env=copy.copy(origin);env.reset();line=[];switch=None
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view)
        if phase2(v):
            if switch is None:switch=env.steps
            a=int(agent.raw(v)[1].argmax())
        else:a=action(v)
        line.append(a);env.step(MOVES[a])
    root=summary(c,env,line);env=copy.copy(origin);env.reset()
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(("76002/"+c["name"]).encode()).digest()[:8],"big"))
    n=len(line);ticks=[int(rng.integers(i*n//8,max(i*n//8+1,(i+1)*n//8))) for i in range(8)]
    oracle=teacher.Oracle(env.level.grid,env.level.goal);samples={};ev={};k=0;vis=0;service_events=[]
    for t,a in enumerate(line):
        if t in ticks:
            v=BlindView.observe(env.view);info=agent.inverse(v);ev[t]=label(v,info,env.level.start,k,vis,t)
            if phase2(v):
                route,prior,m=agent.raw(v);arrays=[np.concatenate((route,augment(v,info,arm)),1) for arm in ("replay","graph")]
            else:
                x,prior,m=agent.inputs(v);arrays=[x,x]
            opts=np.array(oracle.options(env.position,env.fuel,env.health,t,env.limit),np.int32)
            live=m&(opts>0);target=np.zeros(8,bool)
            if live.any():target=live&(opts==opts[live].min())
            else:target[a]=True
            samples[t]=(*arrays,prior,m,target,opts)
        env.step(MOVES[a])
        if env.moved:
            x,y=env.position;s=env.level.grid[y][x]
            if s in "FR":
                k="FR".index(s)+1;vis|=1<<(k-1);service_events.append((t+1,k))
    for t,e in ev.items():
        e["next_event"]=next((kind for tick,kind in service_events if tick>t),3 if root["success"] else 0)
    raw=[samples[t] for t in ticks];evidence=[ev[t] for t in ticks];dest=Path(out)/(c["name"]+".npz")
    np.savez_compressed(dest,**{k:np.stack(col) for k,col in zip(("replay","graph","prior","legal","target","options"),zip(*raw))})
    assert env.status.name==root["status"]
    return dict(**root,ticks=ticks,labels=evidence,sha=sha(dest),after=sum(e["phase2"] for e in evidence),switch=switch)
