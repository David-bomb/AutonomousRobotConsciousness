"""Measure whether accumulated exchanges supply more training histories with consequential alternate moves."""
import argparse
from collections import Counter
import ctypes as ct
from functools import lru_cache
import json
import sys
import numpy as np
from audit_twins import Board,Trip
from early_probe_labels import inputs
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES
from global_atlas import parent
from observable_lookahead import INT


@lru_cache(1)
def sampler():
    dll=ct.CDLL(str(SURVEY/"connected_exchanges.dll"))
    dll.walk_exchanges.argtypes=[ct.c_char_p,ct.c_char_p,ct.c_int,ct.c_int,ct.c_int,ct.c_int,INT,ct.c_int,ct.c_int,
                                 ct.c_uint,ct.c_int,ct.c_void_p,INT]
    return dll


def run(index):
    folder=SURVEY/"connected-exchange-data";folder.mkdir(exist_ok=True)
    path=folder/f"{index:05}.json"
    if path.exists():return
    source,archive,scorer=inputs();row=json.loads(source[index]);record=json.loads(archive.read(f"{index:05}.json"))
    frames=[];base=None
    for frame in record["frames"]:
        if base is None:base=Board(row)
        history=bytes.fromhex(frame["prefix"]);t=len(history);w=base.width;h=base.height
        trip=Trip(base);env=env_for(row);pair=None,None;signals=[];states=[];public=[]
        for k in range(t+1):
            snapshot=trip.snapshot();v=env.view;signals.append([trip.p,snapshot[5],snapshot[6]])
            if k in (0,max(0,t-10),max(0,t-4),t):
                own=int(parent().adjust(v,pair).argmax())
                states.append([trip.p,trip.f,trip.h,k%2])
                public.append(dict(t=k,own=own,legal=[a for a,b in enumerate(base.table[trip.p]) if b!=trip.p]))
            if k<t:
                env.step(MOVES[history[k]]);pair=v.fuel_distance,v.repair_distance;trip.step(history[k])
        samples=[]
        for mode in range(2):
            buf=ct.create_string_buffer(2*w*h);stats=np.zeros(6,np.int32)
            count=sampler().walk_exchanges("".join(row["grid"]).encode(),bytes(trip.memory),w,h,row["fuel"],row["health"],
                np.asarray(signals,np.int32),len(signals),192,291139201+index*501+17*t,mode,buf,stats)
            assert count in (0,1,2),(index,t,mode,count)
            layouts=[]
            for j in range(count):
                flat=buf.raw[j*w*h:(j+1)*w*h].decode()
                alt=Board(dict(row,grid=[flat[k:k+w] for k in range(0,len(flat),w)]))
                sim=Trip(alt);true=Trip(base)
                for k in range(t+1):
                    assert sim.snapshot()==true.snapshot()
                    if k<t:sim.step(history[k]);true.step(history[k])
                points=np.array([*base.points["F"],*base.points["R"],base.goal],np.int32)
                values=np.zeros((len(states),3,8),np.int32)
                assert scorer.prefix_labels((base.tiles+alt.tiles).encode(),w,h,points,np.asarray(states,np.int32),len(states),values)==1
                assert (np.diff(values,axis=1)<=0).all()
                diff=[k for k,(a,b) in enumerate(zip(base.tiles,alt.tiles)) if a!=b]
                assert diff and len(diff)%2==0 and all(trip.memory[k]==ord("?") for k in diff)
                layouts.append(dict(flip=diff,v=values.tolist()))
            samples.append(dict(stats=stats.tolist(),layouts=layouts))
        frames.append(dict(prefix=history.hex(),states=public,samples=samples))
    put(path,encode(dict(index=index,geometry=row["geometry"],frames=frames)))


def summarize(n):
    counts=[Counter(),Counter()];maps=[Counter(),Counter()];split=[[set(),set()] for _ in range(2)];ids=[]
    for index in range(n):
        row=json.loads((SURVEY/"connected-exchange-data"/f"{index:05}.json").read_bytes())
        seen=[set(),set()]
        for f in row["frames"]:
            for mode,s in enumerate(f["samples"]):
                c=counts[mode];c["frames"]+=1
                for label,x in zip(("attempted","proposed","sensors","admitted","different_range"),s["stats"]):c[label]+=x
                for l in s["layouts"]:
                    c["worlds"]+=1;c["hidden_doors_changed"]+=len(l["flip"])
                    for st,v in zip(f["states"],l["v"]):
                        v=np.asarray(v);a=st["own"];legal=st["legal"]
                        if not legal:continue
                        c["positions"]+=1
                        if np.any(v[0,legal]!=v[2,legal]):
                            c["depth_signal"]+=1;seen[mode].add("depth_signal")
                        if v[0,a]==2 and v[2,a]<2 and v[2,legal].max()==2:
                            c["hidden_regret"]+=1;seen[mode].add("hidden_regret");split[mode][int(index%7==0)].add(index)
        for j,g in enumerate(seen):maps[j].update(g)
        if any(seen):ids.append((index,[sorted(x) for x in seen]))
    expand=any(maps[1][k]>maps[0][k] for k in ("depth_signal","hidden_regret"))
    result=dict(maps=n,populations=["single","chain"],counts=counts,distinct=maps,expand=expand,affected=ids,
                hidden_geometries=[[sorted(x) for x in group] for group in split],plan=digest(HERE/"connected-exchanges-plan.json"))
    put(SURVEY/f"connected-exchanges-{n}.json",encode(result));print(n,counts,maps,expand,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("count",type=int,choices=(600,2400));p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if args.count==2400:assert json.loads((SURVEY/"connected-exchanges-600.json").read_bytes())["expand"]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as pool:
        for j,_ in enumerate(pool.map(run,range(args.count),chunksize=6)):
            if j%300==299:print(j+1,flush=True)
    summarize(args.count)
