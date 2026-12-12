"""Допуск только новых карт. Этот модуль никогда не строит обучающие метки действий."""
from collections import Counter
from dataclasses import replace
import hashlib
from pathlib import Path
import numpy as np

from service_skills_maps import (BANDS, COUNTS, MOVES, OUT, ROOT, TYPES, bfs, cardinal, digest,
                                 freeze, graph, identity, read, reserved, shape)
from protocol import course
from policy_impl import batch, encode
from maze.grid import wave


def check_row(row,kind,witness,seen):
    grid=tuple(row["grid"])
    assert max(len(grid),len(grid[0]))<=64
    assert row["task_id"]==identity(row)
    assert row["geometry"]==shape(grid)
    assert row["family"]=="svc1-"+kind and row["stage"]==6
    ride=course.CourseRide(row)
    env=ride.env
    a,b=env.level.start,env.level.goal
    assert cardinal(a,b)==row["heading"]
    assert env.health_period==2 and env.limit==8*len(grid)*len(grid[0])
    def dist(p):
        return {q:d for q,d,_ in wave(grid,[p])}
    da,db=dist(a),dist(b)
    edges=graph(grid)
    assert set(da)==set(edges)==set(db)
    d=da[b]
    assert d==row["shortest"]
    sites={c:[p for p in da if grid[p[1]][p[0]]==c] for c in "FR"}
    both=set(sites["F"]+sites["R"])
    assert all(sites.values()) and all(da[p]+db[p]>d for p in both)
    assert bfs(edges,a,both)[0][b]==d
    horizon={"F":row["fuel"],"R":2*row["health"]}
    needs=row["required"]
    assert set(needs)=={s for s,n in horizon.items() if n<d}
    assert (not needs)==(kind=="skip")
    assert len(needs)==(2 if kind.startswith("both") else 0 if kind=="skip" else 1)
    if needs:
        assert needs[0]==row["first_site"]
    # Each active type has exactly one site reachable before its initial deadline.
    # This proves a lower bound from pairwise distances, independent of the A* search.
    critical=[]
    for s in needs:
        options=[p for p in sites[s] if da[p]<=horizon[s]]
        assert len(options)==1
        critical.append(options[0])
        disabled=dict(row,grid=[line.replace(s,".") for line in grid])
        assert course.CourseRide(disabled).shortest is None
    disabled=dict(row,grid=[line.replace("F",".").replace("R",".") for line in grid])
    assert course.CourseRide(disabled).shortest==(None if needs else d)
    if len(critical)==2:
        first,last=critical
        assert da[last]+dist(last)[first]>horizon[needs[0]]
    ordered=[a]+critical+[b]
    lower=sum(dist(p)[q] for p,q in zip(ordered,ordered[1:]))
    assert ride.shortest==len(witness)==row["feasible_length"]==lower
    lo,hi=BANDS[row["band"]-1]
    if needs:
        assert lo<=lower-d<=hi
    else:
        assert lower==d
    # Compare both sides of the actual public interface at the same position.
    v=ride.view()
    assert not hasattr(v,"fuel") and not hasattr(v,"health")
    assert type(v).observe(replace(env.view,fuel=1,health=1))==v
    cells,coords,local=encode(v)
    packed,_,_=batch([(cells,coords,local)],"cpu")
    assert (cells==1).any() and np.array_equal(packed[0,:len(grid),:len(grid[0])].numpy(),cells)
    assert not packed[0,len(grid):,:].any() and not packed[0,:,len(grid[0]):].any()
    assert (local[5],local[7])==(1.,1.)
    # Replay only the independent construction certificate with the native terminal rule.
    path=[a]
    visits=[]
    for t,ch in enumerate(witness,1):
        inputs=encode(ride.view())
        code=hashlib.sha256(b"".join(np.asarray(z).tobytes() for z in inputs)).digest()
        if code in seen and seen[code][0]!=ch:
            raise ValueError(f"Incompatible witness actions {seen[code][1]} vs {row['name']} at {t}")
        seen[code]=(ch,row["name"])
        reward,done=ride.step(int(ch))
        assert done==(t==lower) and reward==float(done) and env.moved
        path.append(env.position)
        if env.position in both:
            visits.append((t,env.position))
    rec=ride.record()
    assert rec["status"]=="SUCCESS" and rec["steps"]==lower and rec["services"]==needs
    assert rec["reward"]=="log-linear-exp" and rec["actual_return"]==1. and rec["bumps"]==0
    assert list(dict.fromkeys(p for t,p in visits))==critical
    if needs:
        p=critical[0]
        cross=(b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])
        assert cross and (cross>0)==bool(row["side"])
        if kind.endswith("return"):
            # A terminal branch has one legal neighbour. Every finish must traverse it twice.
            tips={v for v in critical if len(edges[v])==1}
            assert len(tips)==(2 if row["topology"]=="two-spurs" else 1)
            assert all(path[t-1]==path[t+1] for t,v in visits if v in tips)
        else:
            assert len(set(path))==len(path)
    else:
        assert not visits
    return dict(name=row["name"],geometry=row["geometry"],required=needs,direct=d,feasible=lower,
        excess=lower-d,services=[t for t,p in visits],first_choice=witness[0],steps=len(witness),
        reversed_edges=sum(u==w for u,w in zip(path,path[2:])),sites=len(both))


def verify(folder=OUT):
    if not __debug__: raise RuntimeError("Run without -O")
    known,sources=reserved()
    generation=read(folder/"generation.json")
    assert sources==generation["source"] and generation["code"]==digest(ROOT/"service_skills_maps.py")
    witnesses=read(folder/"witnesses.json")
    ids=set()
    seen={}
    totals={}
    checks={}
    for split,n in COUNTS.items():
        data=read(folder/(split+".json"))
        assert set(data)==set(TYPES)
        info={}
        for i,k in enumerate(TYPES):
            vs=data[k]
            assert len(vs)==4*n and len({x["name"] for x in vs})==4*n
            assert Counter(x["heading"] for x in vs)=={j:n for j in range(4)}
            assert Counter(x["side"] for x in vs)=={j:2*n for j in range(2)}
            for j in range(4):
                band=[x for x in vs if x["band"]==j+1]
                assert [x["index"] for x in band]==list(range(n))
                assert Counter(x["first_site"] for x in band)=={"F":n//2,"R":n//2}
                assert len({x["heading"] for x in band})==4
            for row in vs:
                assert row["name"].startswith(f"svc1-{split}-{k}-") and row["group"]==i
                key=row["task_id"]
                assert key not in ids and row["geometry"] not in known
                known.add(row["geometry"])
                ids.add(key)
                checks[key]=check_row(row,k,witnesses[key],seen)
            info[k]=dict(tasks=len(vs),order=dict(Counter(x["required"] or "skip" for x in vs)),
                topology=dict(Counter(x["topology"] for x in vs)),
                excess=dict(Counter(x["feasible_length"]-x["shortest"] for x in vs)))
            print(split,k,len(vs),flush=True)
        totals[split]=info
    assert ids==set(witnesses) and len(ids)==1200
    freeze(folder/"certificates.json",checks)
    result=dict(generator=digest(ROOT/"service_skills_maps.py"),verifier=digest(Path(__file__)),
        files={f:digest(folder/f) for f in ("train.json","validation.json","generation.json","witnesses.json","certificates.json")},
        counts=totals,unique_tasks=len(ids),unique_geometries=len(ids),native_witnesses=len(ids),
        optimal_lengths_verified=len(ids),unique_inputs=len(seen),observed_witness_conflicts=0,
        reference_geometries=len(known)-len(ids),collisions=0,training=False)
    freeze(folder/"checks.json",result)
    print("verified",len(ids),"native certificates",len(seen),"distinct public inputs")


if __name__=="__main__":
    verify()
