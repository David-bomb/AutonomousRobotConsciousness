"""Registered public snapshots. Full-map BFS is confined to the external scorer."""
import argparse
from collections import Counter
from functools import lru_cache
import multiprocessing
import time,traceback
import native
from native import BANKS,HERE,RUNS,bank,environment,held_names,lines,log,read,save,schedule,sha,split_bins
from policy_impl import BlindView,Head,MOVES,Policy,np,torch
from maze.environment import Status
from maze.grid import destination,wave

def worker(name):
    row=native.ROWS[name];torch.manual_seed(8302)
    actor=Policy(Head(),"U",native.BASELINE)
    env=environment(row);w=len(env.level.grid[0]);events=[];moves=[]
    @lru_cache(maxsize=32)
    def truth(t):
        return {p:d for p,d,_ in wave(env.level.grid,[(t%w,t//w)])}
    while env.status==Status.RUNNING:
        v=BlindView.observe(env.view);move=actor(v);a=MOVES.index(move)
        if env.steps in (0,5,15,30,55):
            start=time.perf_counter()
            votes,stats,admit,patch,pi,t,k=actor.geometry(v)
            ms=(time.perf_counter()-start)*1000
            pos,goal,tt,_=actor.target(v);assert t==tt
            x,prior,mask,_=actor.encode(v)
            correct=[]
            d=truth(t);distance=d.get(v.position)
            legal=np.array([destination(env.level.grid,v.position,m) is not None for m in MOVES])
            assert not np.any(votes[:,~legal]>1e-12)
            if distance:correct=[i for i in np.flatnonzero(legal) if d.get(destination(env.level.grid,v.position,MOVES[i]))==distance-1]
            score=votes.copy();coverage=votes.sum(1)
            score[:,a]+=1.-coverage
            actual=[int(np.where(mask,prior+2.25*vote,-1.e4).argmax()) for vote in votes]
            assert stats["conflict"]==stats["marginal_errors"]==0 and np.all(votes[:2]<=votes[2:]+1e-12)
            events.append(dict(step=env.steps,pos=pos,goal=goal,target=t,kind=k,memory=v.memory,
                readings=[v.fuel_distance,v.repair_distance],incoming=None if v.last_move is None else v.last_move.name,moved=v.moved,
                gate=bool(admit),patch=patch,island=pi,base=a,legal=np.flatnonzero(legal).tolist(),rank=np.flatnonzero(mask).tolist(),
                true_steps=distance,correct=list(map(int,correct)),vote=votes.tolist(),coverage=coverage.tolist(),argmax=score.argmax(1).tolist(),
                physical=actual,score=score[:,correct].sum(1).tolist(),stat=stats,ms=ms))
        moves.append(str(a));env.step(move)
    return dict(name=name,family=row["family"],moves="".join(moves),steps=env.steps,status=env.status.name,
                refuels=env.refuels,repairs=env.repairs,events=events)

def aggregate(rows):
    g=Counter();maps=[];times=[];changes=[];per={}
    for r in rows:
        local=[];diff=False
        for e in r["events"]:
            j,m,j0,m0=e["coverage"];s=e["stat"]
            g["views"]+=1;g["gate"]+=e["gate"];g["blocks_positive"]+=s["blocks"]>0
            for key,yes in dict(J=j>0,M=m>0,J_unsensed=j0>0,M_unsensed=m0>0,
                    postgate_J_zero=e["gate"] and not j,postgate_M_zero=e["gate"] and not m,
                    J_actual=e["physical"][0]!=e["base"],M_actual=e["physical"][1]!=e["base"],
                    J_M_actual=e["physical"][0]!=e["physical"][1],empty_truth=not e["correct"]).items():g[key]+=yes
            for k,val in s.items():g[k]+=val
            diff|=e["argmax"][0]!=e["argmax"][1]
            local.append(e["score"]);times.append(e["ms"])
        rowmean=np.mean(local,axis=0);maps.append(rowmean);per[r["name"]]=rowmean.tolist()
        if diff:changes.append(r["name"])
    return dict(maps=len(rows),sums=g,mass=np.mean(maps,axis=0).tolist(),changed_maps=changes,per_map=per,
                latency_ms=[float(np.mean(times)),float(np.quantile(times,.95)),float(max(times))])

def main(phase):
    out=RUNS/phase;out.mkdir(exist_ok=False)
    try:
        bins=split_bins(bank("train"));allnames=held_names(bins)
        pilot=[b[0] for b in bins.values()]
        names=pilot if phase=="RB01P" else [n for n in allnames if n not in pilot]
        assert len(names)==(10 if phase=="RB01P" else 86) and not set(names)&{n for b in schedule(bank("train")) for n,_ in b}
        save(out/"inputs.json",dict(names=names,T01=BANKS["train"][1],seed=8303,steps=[0,5,15,30,55]))
        rr=[]
        with multiprocessing.get_context("spawn").Pool(2,initializer=native.setup,initargs=("train",)) as pool:
            for r in pool.imap(worker,names):log(out/"episodes.jsonl",r);rr.append(r)
        if phase=="RB03H":rr=lines(RUNS/"RB01P/episodes.jsonl")+rr
        assert len(set(r["name"] for r in rr))==len(rr)
        target=lambda r:r["family"] in ("chambers","islands")
        groups={"all":rr,"target":[r for r in rr if target(r)],"other":[r for r in rr if not target(r)]}
        for f in bins:groups[f]=[r for r in rr if r["family"]==f]
        result={f:aggregate(z) for f,z in groups.items()}
        result["episodes_sha256"]=sha(out/"episodes.jsonl")
        save(out/"summary.json",result)
        print(phase,[(g,result[g]["sums"]["views"],result[g]["sums"]["J"],result[g]["mass"]) for g in ("all","target","other")],flush=True)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("RB01P","RB03H"));main(p.parse_args().phase)
