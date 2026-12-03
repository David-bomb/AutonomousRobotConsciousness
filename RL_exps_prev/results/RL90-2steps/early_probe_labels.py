"""Collect common-action labels earlier than the original indistinguishable training forks."""
import argparse
from collections import Counter
import ctypes as ct
from functools import lru_cache
import json
import sys
from zipfile import ZipFile
import numpy as np
from audit_twins import Board,variant
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES
from global_atlas import parent
from goal_model import observed_input
from observable_lookahead import INT


@lru_cache(1)
def inputs():
    import torch
    torch.set_num_threads(1)
    dll=ct.CDLL(str(SURVEY/"probe_labels.dll"))
    dll.prefix_labels.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,INT,INT,ct.c_int,INT]
    return ((ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines(),
            ZipFile(HERE/"twin-observations-2400.zip"),dll)


def measure(index):
    directory=SURVEY/"early-probe-labels";directory.mkdir(exist_ok=True)
    path=directory/f"{index:05}.npz"
    if path.is_file():return
    rows,archive,dll=inputs();row=json.loads(rows[index])
    rec=json.loads(archive.read(f"{index:05}.json"));assert row["geometry"]==rec["geometry"]
    examples=[];geoms=[];base=None
    for frame in rec["frames"]:
        versions=frame["variants"]
        if not versions:continue
        if base is None:base=Board(row)
        history=bytes.fromhex(frame["prefix"]);t=len(history)
        def difference(v):
            return ((frame["base"]["safe"]^v["safe"]).bit_count(),(frame["base"]["best"]^v["best"]).bit_count())
        ordinary=next((i for i,v in enumerate(versions) if not v.get("enriched")),0)
        strongest=max(range(len(versions)),key=lambda i:difference(versions[i]))
        prefixes=sorted({0,max(0,t-10),max(0,t-4),t})
        env=env_for(row);pair=None,None;observations=[];states=[]
        for j in range(t+1):
            v=env.view
            if j in prefixes:
                obs,perm=observed_input(v,pair);q=parent().adjust(v,pair);p=v.position[0]+base.width*v.position[1]
                norm=np.empty(8,np.float32);norm[perm]=np.clip(q-q.max(),-12,0)
                legal=np.zeros(8,bool);legal[perm]=np.array(base.table[p])!=p
                observations.append((obs[0],perm,norm,legal,int(perm[int(q.argmax())])))
                states.append((p,v.fuel,v.health,j%2))
            if j<t:
                env.step(MOVES[history[j]]);pair=v.fuel_distance,v.repair_distance
        points=np.asarray([*base.points["F"],*base.points["R"],base.goal],np.int32)
        for order in sorted({ordinary,strongest}):
            alt=variant(row,versions[order]);layout=(base.tiles+"".join(alt["grid"]).replace("A",".")).encode()
            values=np.zeros((len(states),3,8),np.int32)
            assert dll.prefix_labels(layout,base.width,base.height,points,np.asarray(states,np.int32),len(states),values)==1
            assert (np.diff(values,axis=1)<=0).all()
            for j,(obs,perm,q,legal,own) in enumerate(observations):
                aligned=np.empty((3,8),np.uint8);aligned[:,perm]=values[j]
                examples.append((obs,q,legal,own,aligned,prefixes[j],t,int(order!=ordinary)))
                geoms.append([versions[order]["opened"],versions[order]["closed"]])
    keys=("x","q","legal","own","values","t","end","enriched")
    data={k:np.asarray([row[j] for row in examples]) for j,k in enumerate(keys)}
    tmp=path.with_suffix(".partial")
    with tmp.open("wb") as stream:np.savez_compressed(stream,**data,geometry=rec["geometry"],variants=geoms)
    tmp.replace(path)


def aggregate(n):
    counts=[Counter(),Counter()];pot=[Counter(),Counter()]
    for i in range(n):
        with np.load(SURVEY/"early-probe-labels"/f"{i:05}.npz") as rows:
            val=int(i%7==0);c=counts[val];group=set()
            c["maps"]+=1
            for values,mask,own,j,t in zip(*(rows[k] for k in ("values","legal","own","t","end"))):
                if not mask.any():continue
                c["examples"]+=1
                for h in range(3):
                    if values[h,mask].max()==2 and values[h,own]<2:
                        group.add(f"opportunity{h}");c[f"opportunity{h}"]+=1
                if np.any(values[0,mask]!=values[2,mask]):
                    group.add("depth_signal");c["depth_signal"]+=1
                if values[2,mask].max()==2 and values[2,own]<2 and values[0,own]==2:
                    group.add("hidden_regret");c["hidden_regret"]+=1
                    if j<t:group.add("early_hidden_regret");c["early_hidden_regret"]+=1
            pot[val].update(group)
    sufficient=pot[0]["depth_signal"]>=25 and pot[1]["depth_signal"]>=5
    out=dict(plan=digest(HERE/"early-probe-labels-plan.json"),maps=n,examples=counts,distinct_maps=pot,qualifies_for_fit=sufficient)
    put(SURVEY/f"early-probe-labels-{n}.json",encode(out));print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--count",type=int,default=2400);p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as executor:
        for j,_ in enumerate(executor.map(measure,range(args.count),chunksize=8)):
            if (j+1)%400==0:print(j+1,flush=True)
    aggregate(args.count)
