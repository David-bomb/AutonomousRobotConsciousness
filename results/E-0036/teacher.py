"""Privileged T00 teacher. The deployable actor does not import this module."""
from functools import lru_cache

import numpy as np
from maze.environment import Status
from maze.grid import destination, locations, wave
from policy_impl import MOVES, BlindView, Encoder


class Teacher:
    def __init__(self,level):
        self.level=level
        self.sites=([level.goal],locations(level.grid,"F"),locations(level.grid,"R"))
        self.field=lru_cache(None)(self._field)
        self.neighbors=lru_cache(None)(self._neighbors)

    def _field(self,site):
        return {p:d for p,d,_ in wave(self.level.grid,[site])}

    def _neighbors(self,pos):
        return [destination(self.level.grid,pos,m) for m in MOVES]

    def target(self,pos,k):
        available=[s for s in self.sites[k] if pos in self.field(s)]
        if not available:
            return None
        goal_distance=self.field(self.level.goal)
        return min(available,key=lambda s:(self.field(s)[pos],goal_distance.get(s,10**6),s))

    def optimal(self,pos,site):
        dist=self.field(site)
        return np.array([dest is not None and dist.get(dest,10**6)==dist[pos]-1
                         for dest in self.neighbors(pos)],dtype=bool)

    def trial(self,env,order):
        commands,labels=[],[]
        for k in order:
            site=self.target(env.position,k)
            if site is None:
                return None
            while env.position!=site and env.status is Status.RUNNING:
                opt=self.optimal(env.position,site)
                a=int(np.flatnonzero(opt)[0])
                labels.append((k,site))
                commands.append(str(a))
                env.step(MOVES[a])
            if env.status is not Status.RUNNING:
                break
        return dict(order=list(order),status=env.status.name,moves="".join(commands)),labels


def collect(base_env,split,name,family):
    teacher=Teacher(base_env.level)
    trials=[]
    labels=[]
    for order in ((0,),(1,0),(2,0),(1,2,0),(2,1,0)):
        base_env.reset()
        trial=teacher.trial(base_env,order)
        if trial is None:
            trials.append(dict(order=list(order),status="UNAVAILABLE",moves=""))
            labels.append([])
        else:
            trace,lab=trial
            trials.append(trace)
            labels.append(lab)
    eligible=[j for j,t in enumerate(trials) if t["status"] not in ("UNAVAILABLE","RUNNING")]
    if not eligible:
        raise ValueError(f"No terminating teacher plan {name}")
    best=max(eligible,key=lambda j:(trials[j]["status"]=="SUCCESS",
                   (-1 if trials[j]["status"]=="SUCCESS" else 1)*len(trials[j]["moves"])))
    trace=trials[best]
    record=dict(name=name,family=family,split=split,trials=trials,best=best,points=[],segments=[])
    samples=[]
    if trace["status"]!="SUCCESS":
        return record,samples
    labels=labels[best]
    seq=trace["moves"]
    scheduled=set(np.linspace(0,len(seq)-1,min(len(seq),32),dtype=int).tolist())
    base_env.reset()
    encoder=Encoder()
    previous=None
    for index,(letter,(kind,site)) in enumerate(zip(seq,labels,strict=True)):
        if (kind,site)!=previous and kind:
            record["segments"].append(dict(step=index,k=kind,site=site))
        previous=(kind,site)
        if index in scheduled:
            view=BlindView.observe(base_env.view)
            supported=teacher.optimal(base_env.position,site)
            descend=np.zeros(8,bool)
            d=(None,view.fuel_distance,view.repair_distance)[kind]
            if kind and d and d>0:
                distances=base_env._lengths["FR"[kind-1]]
                descend=np.array([dest is not None and distances.get(dest,10**6)==d-1
                                  for dest in teacher.neighbors(base_env.position)])
            samples.append((*encoder.encode(view),kind,supported,descend))
            record["points"].append(dict(step=index,k=kind,site=site,d=d,position=view.position))
        base_env.step(MOVES[int(letter)])
    if base_env.status is not Status.SUCCESS or base_env.steps!=len(seq):
        raise ValueError("Selected teacher did not replay")
    return record,samples
