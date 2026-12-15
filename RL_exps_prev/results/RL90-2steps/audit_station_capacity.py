"""Validate service-resource thresholds against explicit finite-state physics and the earlier teacher."""
from collections import Counter,defaultdict,deque
import ctypes as ct
import json
import sys
import numpy as np
from audit_fuel_gradient import Board,Trip
from prepare_wave3 import HERE,ROOT,SURVEY,encode,put,digest


def native(b,queries,capacity):
    lib=ct.CDLL(str(SURVEY/"station_capacity.dll"))
    fn=lib.station_capacity
    ints=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    fn.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ints,ints,ct.c_int,ct.c_int,
                 np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")]
    sites=np.array([*b.points["F"],*b.points["R"],b.goal],np.int32)
    out=np.zeros((len(queries),2,9),np.uint8)
    assert fn(b.tiles.encode(),b.width,b.height,sites,np.array(queries,np.int32),len(queries),capacity,out)==1
    return out


def full_physics(b,capacity,queries,waiting):
    reverse=defaultdict(list);winning=set();trans={}
    for state in queries:
        p,f,h,phase=state;children=[]
        for q in b.table[p]:
            moved=q!=p;target=b.tiles[q]
            if not waiting and not moved:children.append(None);continue
            ff=capacity if moved and target=="F" else f-1
            hh=capacity if moved and target=="R" else h-phase
            if q==b.goal:
                winning.add(state);children.append(True)
            elif min(ff,hh)>0:
                next_state=q,ff,hh,1-phase
                reverse[next_state].append(state);children.append(next_state)
            else:children.append(None)
        trans[state]=children
    pending=deque(winning)
    while pending:
        s=pending.popleft()
        for p in reverse[s]:
            if p not in winning:winning.add(p);pending.append(p)
    return np.array([[s in winning,*[m is True or m in winning for m in trans[s]]] for s in queries],np.uint8)


def toy():
    rng=np.random.default_rng(29113571);sums=Counter();example=None
    for k in range(30):
        w=9;h=7
        walls=np.full((h,w),"#",dtype="U1")
        if k%4==0:
            walls[1,1:-1]=".";walls[3,1:-1]=".";walls[5,1:-1]=".";walls[2,-2]=".";walls[4,1]="."
        else:walls[1:-1,1:-1]=np.where(rng.random((h-2,w-2))<.28,"#",".")
        pts=np.flatnonzero(walls.ravel()==".");labels=rng.choice(pts,size=6,replace=False)
        walls.ravel()[labels]=list("ABFFRR")
        b=Board(dict(grid=["".join(s) for s in walls],fuel=4,health=4));cap=3+k%4
        q=[(p,f,h,s) for p in b.table if p!=b.goal for f in range(1,cap+1) for h in range(1,cap+1) for s in (0,1)]
        out=native(b,q,cap)
        for m in (0,1):
            ref=full_physics(b,cap,q,bool(m))
            if not np.array_equal(ref,out[:,m]):
                i,j=np.argwhere(ref!=out[:,m])[0];raise AssertionError((k,m,q[i],j,ref[i],out[i,m],b.row["grid"]))
        extra=(out[:,1,0]>out[:,0,0])
        sums.update(boards=1,states=len(q),checked=len(q)*18,additional_viable=int(extra.sum()))
        if extra.any() and example is None:
            i=int(np.flatnonzero(extra)[0]);example=dict(grid=b.row["grid"],capacity=cap,state=q[i],answers=out[i].tolist())
    return dict(counts=sums,example=example)


def actual():
    sys.path.insert(0,str(SURVEY))
    from clone_wave4 import env_for
    from late_opportunities import teacher
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    points=defaultdict(set)
    critical={}
    for rec in json.loads((SURVEY/"conditioned-tree-audit.json").read_bytes())["records"]:
        key=(rec["index"],rec["t"]);points[key[0]].add(key[1])
        if rec["tag"]=="last_viable":critical[key]=rec["incumbent"]
    rng=np.random.default_rng(29113572);metrics=Counter();extra=[]
    for i,times in points.items():
        row=json.loads(raw[i]);b=Board(row);trip=Trip(b);level=env_for(row).level;oracle=teacher.Teacher(level)
        log=bytes.fromhex(json.loads((SURVEY/"late-opportunity-data"/f"{i:05}.json").read_bytes())["base"]["actions"])
        states=[];orig=[]
        for t,a in enumerate(log):
            if t in times:
                real=(trip.p,trip.f,trip.h,t%2)
                states.append(real);orig.append((t,True))
                states.append((trip.p,int(rng.integers(1,101)),int(rng.integers(1,101)),1-t%2));orig.append((t,False))
            if t>=max(times):break
            trip.step(a)
        out=native(b,states,100)
        for n,(p,f,h,e) in enumerate(states):
            xy=lambda q:(q%b.width,q//b.width)
            expected=[oracle.remaining(xy(p),f,h,e)<teacher.INF];legal=[]
            for q in b.table[p]:
                legal.append(q!=p)
                ff=100 if b.tiles[q]=="F" else f-1
                hh=100 if b.tiles[q]=="R" else h-e
                expected.append(q!=p and oracle.remaining(xy(q),ff,hh,1-e)<teacher.INF)
            assert np.array_equal(out[n,0],expected),(i,orig[n],states[n],expected,out[n,0])
            assert np.all(out[n,1]>=out[n,0])
            t,is_real=orig[n];difference=out[n,1,1:]>out[n,0,1:]
            metrics.update(states=1,teacher_tests=9,extra_viable=int(out[n,1,0]>out[n,0,0]),
                           extra_legal_actions=int((difference&legal).sum()))
            if is_real and (i,t) in critical:
                own=critical[i,t];metrics["irreversible_checked"]+=1
                metrics["irreversible_changed_by_wait"]+=int(out[n,1,own+1]>out[n,0,own+1])
            if (difference&legal).any() or out[n,1,0]>out[n,0,0]:
                extra.append(dict(i=i,t=t,actual=is_real,state=[p,f,h,e],legal=legal,answers=out[n].tolist()))
    return dict(counts=metrics,extra=extra)


if __name__=="__main__":
    a=toy();print("independent explicit physics",a,flush=True)
    b=actual();print("training checks",b["counts"],flush=True)
    put(SURVEY/"station-capacity-audit.json",encode(dict(toy=a,training=b,plan=digest(HERE/"station-capacity-plan.json"),
        native=digest(SURVEY/"station_capacity.dll"),source=digest(SURVEY/"station_capacity.h"))))
