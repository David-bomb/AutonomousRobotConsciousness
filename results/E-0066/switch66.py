"""Diagnostic frame varies with the public view only; user-visible policy selection excludes it."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import hashlib,json,time,multiprocessing as mp
from actor66 import MOVES,BlindView,Orbit,choose,initial
from common66 import REFS,RUNS,Status,bank,begin,env_for,lines,read,record,secure,setup,write
from evaluate66 import summary


def trip(job):
    row,engine=job;env=env_for(row);orbit=Orbit(initial(),engine)
    moves=[];frames=[];ties=[];near=[];start=time.perf_counter()
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view)
        raw=json.dumps([66005,v.memory,v.window,v.position,v.dx,v.dy,v.fuel_distance,v.repair_distance,
                        None if v.last_move is None else MOVES.index(v.last_move),v.moved],separators=(",",":")).encode()
        g=hashlib.sha256(raw).digest()[0]&7
        z=orbit.score(v,g);a=choose(z,g)
        moves.append(str(a));frames.append(str(g));ties.append(str(int((z==z.max()).sum())))
        near.append(str(int((z>=z.max()-1.e-6).sum())));env.step(MOVES[a])
    return engine,dict(name=row["name"],family=row["family"],status=env.status.name,
            success=int(env.status is Status.SUCCESS),steps=env.steps,refuels=env.refuels,repairs=env.repairs,
            moves="".join(moves),frames="".join(frames),ties="".join(ties),near="".join(near),
            switches=sum(a!=b for a,b in zip(frames,frames[1:])),seconds=time.perf_counter()-start,frame_evaluations=orbit.calls)


if __name__=="__main__":
    assert read(RUNS/"S01/summary.json")["I-g0"]["score"]==59
    out=begin("S02v",["switch66.py","evaluate66.py"]);rows=bank("dev")
    with mp.get_context("spawn").Pool(3,initializer=setup) as pool:
        for engine,r in pool.imap_unordered(trip,[(r,e) for e in "IG" for r in rows]):
            record(out/f"{engine}.jsonl",r)
    result={}
    for e in "IG":
        secure(REFS[e]);rows=lines(out/f"{e}.jsonl");refs={r["name"]:r for r in lines(REFS[e])}
        assert len(rows)==len(set(r["name"] for r in rows))==100
        result[e]=summary(rows,refs);result[e]["switches"]=sum(r["switches"] for r in rows)
    write(out/"summary.json",result)
