"""Пересчёт входов и переходов ряда карт из штатных физических историй."""
from collections import Counter, defaultdict
import sys
import time
import numpy as np
from lock91 import BANK,BR,HERE,ROOT,TAPES,get,rows,sha,write

sys.path[:0]=[str(ROOT/"results/E-0079"),str(ROOT/"results/E-0018"),str(ROOT)]
import service_expert
import torch
from policy import MOVES, BlindView
from maze.environment import Environment, Status
from maze.levels import Level

BASE=ROOT/"results/E-0041/runs/Y05/frozen.pt"
def features(v,network,encoder):
    ctx,prior,raw=encoder.encode(v)
    score=network(torch.from_numpy(ctx),torch.from_numpy(prior),torch.from_numpy(raw))
    dx,dy=zip(*(m.value for m in MOVES))
    legal=[j for j in range(8) if all(v.window[y][x] not in ("#","?") for x,y in
             ((1+dx[j],1+dy[j]),(1+dx[j],1),(1,1+dy[j])))]
    kept=[int(a) for a in raw if a in legal]
    fallback=not legal or len(kept)<2
    if not kept:
        kept=[legal[0] if legal else int(raw[0])]
    a,b=kept[0],kept[-1]
    anchor=int(b!=a and int(score.argmax())==b)
    w,h=len(v.memory[0]),len(v.memory)
    px,py=v.position
    here=v.memory[py][px]
    dirs=(0,0) if v.last_move is None else v.last_move.value
    content="".join(v.memory)
    kind=int(np.argmax(ctx[:3])) if np.any(ctx[:3]) else 3
    bucket=8*kind+4*int(v.last_move is None)+2*int(dx[a]*dx[b]+dy[a]*dy[b]<0)+int(here in ("F","R"))
    x=np.array([*ctx,*[int(j==a) for j in range(8)],*[int(j==b) for j in range(8)],
                np.clip(prior[1],-5,5)/5 if b!=a else 0,1 if anchor else -1,w/64,h/64,
                px/max(w-1,1),py/max(h-1,1),v.dx/max(w-1,1),v.dy/max(h-1,1),
                *[-1.0 if d is None else min(3.,d/50.) for d in (v.fuel_distance,v.repair_distance)],
                v.last_move is None,-1 if v.moved is None else int(v.moved),*dirs,
                1-content.count("?")/len(content),np.log1p(content.count("F"))/4,np.log1p(content.count("R"))/4,
                here=="F",here=="R"],np.float32)
    assert x.shape==(45,)
    return x,(a,b),bucket,anchor,fallback


def native(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def verify(case,logs,meta,path,network,encoder):
    counters=Counter()
    states={};actions={};buckets={};public=defaultdict(lambda:defaultdict(set))
    latent=defaultdict(lambda:defaultdict(set))
    counted=np.zeros((32,2),np.int64)
    local=list(meta["episodes"])
    with np.load(path) as arrays:
        ptr=0
        for tape,episode in zip(logs,local,strict=True):
            ident=tape["id"]
            assert ident==episode["id"]
            source=tuple(ident.split("-")[-2:])
            env=native(case)
            for t,command in enumerate(tape["moves"]):
                v=BlindView.observe(env.view);sid=states.setdefault(v,len(states))
                if sid not in actions:
                    x,p,bucket,anchor,fallback=features(v,network,encoder)
                    assert np.array_equal(x,arrays["x"][sid]),(case["name"],sid,"x")
                    assert tuple(arrays["pair"][sid])==p and arrays["anchor"][sid]==anchor
                    assert arrays["bucket"][sid]==bucket
                    counters["fallback"]+=int(fallback)
                    actions[sid]=p;buckets[sid]=bucket
                p=actions[sid];a=int(command);slot=p.index(a)
                public[sid][slot].add(source)
                if p[0]!=p[1]:
                    latent[(sid,t,env.fuel,env.health)][slot].add(source)
                env.step(MOVES[a])
                terminal=env.status is not Status.RUNNING
                successor=sid if terminal else states.setdefault(BlindView.observe(env.view),len(states))
                expected=(sid,successor,slot,int(terminal),int(env.status is Status.SUCCESS))
                assert tuple(arrays["transitions"][ptr])==expected,(ident,t)
                ptr+=1
                counters["terminals"]+=terminal
            assert (env.steps,env.status.name,env.refuels,env.repairs)==tuple(episode[k] for k in ("steps","status","refuels","repairs"))
            assert all(tape[k]==episode[k] for k in ("steps","status","refuels","repairs"))
        assert ptr==len(arrays["transitions"])==meta["transitions"]
    for sid,slots in public.items():
        if actions[sid][0]!=actions[sid][1]:
            for s in slots:
                counted[buckets[sid],s]+=1
    def conflict(slots):
        return any(aa!=bb for aa in slots.get(0,()) for bb in slots.get(1,()))
    stats=dict(states=len(states),public_two=sum(map(conflict,public.values())),full_two=sum(map(conflict,latent.values())),
               fallback=counters["fallback"])
    assert all(meta[k]==v for k,v in stats.items()) and np.array_equal(counted,meta["count"])
    return dict(**stats,transitions=ptr,episodes=len(logs),terminals=counters["terminals"])

def main():
    before=time.perf_counter();torch.set_num_threads(1)
    directory=BR/"runs/EX-BUF"
    meta=rows(directory/"decoded.jsonl")
    author=get(directory/"summary.json")
    lock=get(BR/"runs/EX-LOCK/split.json")
    own=get(HERE/"RV91-L.json")
    assert all(set(lock[k])==set(ns) for k,ns in own["split"].items())
    bank={r["name"]:r for r in rows(BANK)}
    traces=defaultdict(list)
    for p in TAPES:
        for r in rows(p):
            traces[r["name"]].append(r)
    measurements={r["name"]:r for r in meta}
    assert sorted(traces)==sorted(measurements) and len(measurements)==688
    selected={}
    for n in lock["fit"]:
        if n in traces:
            selected.setdefault(bank[n]["family"],n)
    assert len(selected)==10
    assert sha(BASE)=="a1317dfd93dbd5bedc4402d676724a02170244384c425cec638f39e7c859ec9a"
    network=service_expert.Network().eval()
    network.load_state_dict(torch.load(BASE,map_location="cpu",weights_only=True))
    enc=service_expert.Encoder(network)
    aggregate=np.zeros((32,2),int);maps=np.zeros((32,2),int)
    bymap={}
    with torch.inference_mode():
        for n,r in measurements.items():
            path=directory/"maps"/(n+".npz")
            assert sha(path)==r["sha256"]
            assert (n in lock["fit"])==(r["role"]=="fit")
            if r["role"]=="fit":
                aggregate+=r["count"];maps+=np.array(r["count"])>0
            if n in selected.values():
                bymap[n]=verify(bank[n],traces[n],r,path,network,enc)
    assert np.array_equal(aggregate,author["counts"]) and np.array_equal(maps,author["maps"])
    assert np.array_equal((aggregate>=16)&(maps>=4),author["support"])
    out=dict(sha_files=len(meta),selected=bymap,
             totals=dict(sum((Counter(v) for v in bymap.values()),Counter())),
             summary_sha256=sha(directory/"summary.json"),seconds=time.perf_counter()-before)
    write(HERE/"RV91-B.json",out)
    print(out["totals"],out["seconds"])
if __name__=="__main__":
    main()

