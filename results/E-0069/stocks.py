import hashlib
import numpy as np

from common import GEN,LABELS,ROUTES,TRAIN,RUN,checked,dump,append,level,read,start,subset
from maze.grid import wave


def pmf(spec):
    p = np.zeros(101,float)
    lo = spec["lo"]
    ends = spec["ends"]
    for hi in ends:
        p[lo:hi+1] += 1/(len(ends)*(hi-lo+1))
    assert np.isclose(p.sum(),1.) and not p[0]
    return p


def law(row,label,witness):
    lev = level(row)
    assert label["name"]==witness["name"]==row["name"] and label["path"]==witness["path"]
    path = [tuple(q) for q in label["path"]]
    assert path[0]==lev.start and path[-1]==lev.goal and label["family"]==row["family"]
    direct = next(d for p,d,_ in wave(lev.grid,[lev.start]) if p==lev.goal)
    length = len(path)-1
    laws = []
    for sym,k,s0 in (("F",1,lev.fuel),("R",2,lev.health)):
        e = next((t for t,(x,y) in enumerate(path[1:],1) if lev.grid[y][x]==sym),length)
        needed = sym in label["kinds"]
        lo = (e+k-1)//k if needed else (length+k-1)//k
        ends = [min(100,(direct-1)//k)] if needed else [min(100,lo+c) for c in (4,12,30,85)]
        assert 1<=lo<=min(ends)<=max(ends)<=100
        spec = dict(kind=sym,needed=needed,first=e,lo=lo,ends=ends)
        assert pmf(spec)[s0]>0
        laws.append(spec)
    return dict(name=row["name"],family=row["family"],witness_steps=length,direct=direct,laws=laws)


def sample(laws,seed):
    rng = np.random.default_rng(seed)
    return tuple(int(rng.choice(101,p=pmf(spec))) for spec in laws)


def thresholds(rich):
    if rich["status"]!="SUCCESS":
        return None
    events = rich["events"]
    assert events.endswith("B")
    f = events.index("F")+1 if "F" in events else len(events)
    t = events.index("R")+1 if "R" in events else len(events)
    return f,(t+1)//2


def probability(laws,threshold):
    if threshold is None:
        return 0.
    p = [pmf(s)[a:].sum() for s,a in zip(laws,threshold)]
    return float(np.clip(np.prod(p),0.,1.))


def outcome(events,fuel,health,max_status):
    for t,c in enumerate(events,1):
        fuel -= 1
        health -= t%2==0
        if c=="F":
            fuel = 100
        if c=="R":
            health = 100
        if c=="B":
            return "SUCCESS",t
        if fuel==0:
            return "EMPTY",t
        if health==0:
            return "BROKEN",t
    assert max_status=="LIMIT"
    return "LIMIT",len(events)


def main():
    out = start("ST69-LAW")
    checked(GEN)
    rows = read(TRAIN)
    panel = []
    for fam in sorted({r["family"] for r in rows}):
        pool = sorted((r for r in rows if r["family"]==fam),
                      key=lambda r:hashlib.sha256(("69001/"+r["name"]).encode()).digest())
        panel.extend(pool[:48])
    names = {r["name"] for r in panel}
    assert len(names)==480
    labels = subset(LABELS,names)
    witnesses = subset(ROUTES,names)
    for r in panel:
        append(out/"laws.jsonl",law(r,labels[r["name"]],witnesses[r["name"]]))
    dump(out/"panel.json",[r["name"] for r in panel])


if __name__=="__main__":
    main()
