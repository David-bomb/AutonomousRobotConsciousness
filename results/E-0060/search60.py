"""Privileged T01-only binary search and native counterfactual rollouts. No actor imports this file."""
from functools import lru_cache
import gzip,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from common60 import BlindView,HERE,MOVES,Policy,ROOT,Status,features,fresh,make,model,sample_seed,sha,summary
sys.path.insert(0,str(ROOT/"results/E-0052"))
from oracle52 import Oracle


class Case:
    def __init__(self,c):
        self.case=c;self.origin=make(c);level=self.origin.level
        self.oracle=Oracle(level.grid,level.goal)
        self.fast=features.guard.GuardedPolicy(features.frozen()[0])
        # Every key is a complete immutable BlindView. Branches share only this pure action computation.
        self.action=lru_cache(maxsize=1536)(lambda v:MOVES.index(self.fast(v)))
        self.options=lru_cache(maxsize=2048)(lambda s:self.oracle.options(s[:2],s[2],s[3],s[4],self.origin.limit))

    def run(self,prefix):
        env=fresh(self.origin);seq=[];states=[]
        while env.status is Status.RUNNING:
            t=env.steps;states.append((*env.position,env.fuel,env.health,t))
            a=int(prefix[t]) if t<len(prefix) else self.action(BlindView.observe(env.view))
            seq.append(a);env.step(MOVES[a])
        if env.steps<len(prefix):raise ValueError("unreached physical intervention")
        return summary(self.case,env,seq),states

    def observation(self,moves,t):
        env=fresh(self.origin)
        for ch in moves[:t]:env.step(MOVES[int(ch)])
        assert env.steps==t and env.status is Status.RUNNING
        return BlindView.observe(env.view)

    def boundary(self,states,line,start=0):
        lo=start;hi=len(states);queries=0
        if not any(n>0 for n in self.options(states[lo])):raise ValueError("expected viable lower endpoint")
        while hi-lo>1:
            mid=(lo+hi)//2;queries+=1
            if any(n>0 for n in self.options(states[mid])):lo=mid
            else:hi=mid
        opt=list(self.options(states[lo]))
        next_opt=None if hi==len(states) else list(self.options(states[hi]))
        a=int(line[lo])
        if max(opt)<=0 or opt[a]!=-1 or (next_opt and max(next_opt)>0):raise ValueError("bad binary certificate")
        v=self.observation(line,lo);mask=features.legal(v)
        assert mask[a] and self.action(v)==a
        legal=[j for j in range(8) if mask[j] and opt[j]>0]
        return dict(t=lo,state=states[lo],chosen=a,options=opt,legal_live=legal,
                    successor=None if next_opt is None else states[hi],next_options=next_opt,bisections=queries)


def branches(case,root,states):
    line=root["moves"];fatal=case.boundary(states,line);t=fatal["t"]
    by={};ones=[];twos={};logs=[]
    for a in fatal["legal_live"]:
        r,ss=case.run(line[:t]+str(a));rec=dict(first=a,trip=r,children=[],boundary=None)
        logs.append(rec);by[a]=(r,ss,rec)
        if r["success"]:ones.append(a)
    if not ones:
        for a,(r,ss,rec) in by.items():
            f=case.boundary(ss,r["moves"],t+1);rec["boundary"]=f;b=f["t"]
            for j in f["legal_live"]:
                row,_=case.run(r["moves"][:b]+str(j));rec["children"].append(dict(second=j,trip=row))
                if row["success"]:twos.setdefault(a,[]).append(j)
    return fatal,ones,twos,logs


def label_case(job):
    c,out=job;case=Case(c);root,states=case.run("");line=root["moves"]
    dest=Path(out)/c["name"];dest.mkdir(exist_ok=False)
    fatal=None;ones=[];twos={};logs=[]
    initially_viable=max(case.options(states[0]))>0
    if not initially_viable:raise ValueError("T01 positive witness contradicted at start: "+c["name"])
    if not root["success"]:fatal,ones,twos,logs=branches(case,root,states)
    rng=np.random.default_rng(sample_seed(c["name"]));end=len(line)-1 if fatal is None else fatal["t"]
    draw=lambda lo,hi:int(rng.integers(lo,hi+1))
    common=[("root",draw(0,end)) for _ in range(3)]
    uniform_first=("root",draw(0,end));focus_first=("root",end) if fatal is not None else uniform_first
    target_sets={}
    if fatal:target_sets[("root",end)]=ones or list(twos)
    paths={"root":line}
    if twos:
        a=min(twos);chosen=next(r for r in logs if r["first"]==a)
        child=str(a);cut=chosen["boundary"]["t"];paths[child]=chosen["trip"]["moves"]
        target_sets[(child,cut)]=twos[a]
        focus_second=(child,cut);uniform_second=(child,draw(end+1,cut))
    else:focus_second=uniform_second=("root",draw(0,end))
    actor=Policy(model());memo={};annotations={}
    def example(key):
        if key not in memo:
            path,t=key;env=fresh(case.origin)
            for ch in paths[path][:t]:env.step(MOVES[int(ch)])
            v=BlindView.observe(env.view);x,b,m=actor.inputs(v)
            assert int(b)==case.action(v)
            opts=case.options((*env.position,env.fuel,env.health,t))
            target=np.zeros(8,bool);target[target_sets.get(key,[])]=True
            assert not target[int(b)] and not (target&~m).any()
            annotations[key]=dict(view_sha=hashlib.sha256(repr(v).encode("utf-8")).hexdigest(),
                options=list(opts),legal=m.tolist(),base=int(b),target=np.flatnonzero(target).tolist())
            memo[key]=(x,b,m,target)
        return memo[key]
    audit={}
    for arm,keys in (("focus",common+[focus_first,focus_second]),("uniform",common+[uniform_first,uniform_second])):
        arr=[example(k) for k in keys]
        arrays={k:np.stack(col) for k,col in zip(("x","base","legal","target"),zip(*arr))}
        p=dest/(arm+".npz");np.savez_compressed(p,**arrays)
        audit[arm]=dict(positions=keys,sha256=sha(p),positive=int(arrays["target"].any(1).sum()),
                        evidence=[annotations[k] for k in keys])
    raw=dest/"branches.json.gz"
    with gzip.open(raw,"wt",encoding="utf-8") as file:
        json.dump(dict(root=root,states=states,fatal=fatal,singles=ones,doubles=twos,branches=logs,examples=audit),file)
    return dict(name=c["name"],family=c["family"],status=root["status"],steps=root["steps"],success=root["success"],initially_viable=initially_viable,
                fatal=None if fatal is None else fatal["t"],only_hits=fatal is not None and not fatal["legal_live"],
                single=bool(ones),double=bool(twos),one_moves=ones,two_moves=list(twos),trials1=len(logs),
                trials2=sum(len(r["children"]) for r in logs),examples=audit,raw_sha=sha(raw))


def raw_record(folder,name):
    with gzip.open(Path(folder)/name/"branches.json.gz","rt",encoding="utf-8") as f:return json.load(f)


def linear(job):
    c,folder=job;case=Case(c);r=raw_record(folder,c["name"])
    values=[max(case.options(tuple(s)))>0 for s in r["states"]]+[False]
    expected=[i<=r["fatal"]["t"] for i in range(len(values))]
    if values!=expected:raise ValueError(c["name"])
    from check_oracle import reference
    checks=[]
    for t in sorted({max(0,r["fatal"]["t"]-1),r["fatal"]["t"],min(r["fatal"]["t"]+1,len(values)-2)}):
        x,y,f,h,step=r["states"][t];limit=min(case.origin.limit,step+5)
        grid=case.origin.level.grid;goal=case.origin.level.goal
        ref=reference(grid,goal,(x,y),f,h,step,limit)
        got=case.oracle.options((x,y),f,h,step,limit)
        if tuple(got)!=tuple(ref):raise ValueError(("short BFS",c["name"],t,ref,got))
        checks.append(dict(t=step,limit=limit,options=list(ref)))
    return dict(name=c["name"],n=len(values),fatal=r["fatal"]["t"],agree=True,short_bfs=checks)


def exhaust(job):
    c,folder,end=job;case=Case(c);r=raw_record(folder,c["name"])
    assert r["doubles"] and not r["singles"]
    line=r["root"]["moves"];t=r["fatal"]["t"];trials=[];tested_points=0
    # The boundary itself was exhaustively tested in the main stage. Try every earlier tick.
    env=fresh(case.origin)
    for j in range(t):
        if time.time()>=end:return dict(name=c["name"],status="open-time",points=tested_points,fatal=t,trials=trials)
        v=BlindView.observe(env.view);base=int(line[j]);assert case.action(v)==base
        opts=case.options((*env.position,env.fuel,env.health,j));legal=features.legal(v)
        for a,n in enumerate(opts):
            if a==base or n<=0 or not legal[a]:continue
            if time.time()>=end:return dict(name=c["name"],status="open-time",points=tested_points,fatal=t,trials=trials)
            row,_=case.run(line[:j]+str(a));trials.append(dict(t=j,a=a,trip=row))
            if row["success"]:return dict(name=c["name"],status="earlier-single",points=tested_points,fatal=t,trials=trials)
        env.step(MOVES[base]);tested_points+=1
    return dict(name=c["name"],status="at-least-two",points=tested_points,fatal=t,trials=trials)
