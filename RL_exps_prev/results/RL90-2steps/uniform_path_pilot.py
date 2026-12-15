"""Evaluate calibrated tree-path counts on separate real early decisions, including every abstention."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
os.environ["OPENBLAS_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
from closed_branch_pilot import source
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES,Status
from global_atlas import parent
from uniform_tree_paths import Forest,Unsupported
from walk_grammar import augmented,effects,ranker
from fuel_walk_policy import inputs
from maze.grid import destination


def run(i):
    import torch
    torch.set_num_threads(1)
    out=SURVEY/"uniform-path-pilot"/f"{i:05}.json";out.parent.mkdir(exist_ok=True)
    if out.is_file():return
    row=json.loads(source()[i]);env=env_for(row);pair=(None,None)
    record=dict(index=i,geometry=row["geometry"],family=row["family"],tier=row["tier"],status="no eligible fork")
    for t in range(48):
        if env.status!=Status.RUNNING or env.refuels:break
        v=env.view;own=int(parent().adjust(v,pair).argmax())
        legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
        if 2<=v.fuel_distance<=25 and 0<=v.fuel-v.fuel_distance<=5 and legal.sum()>=2:
            raw="".join(v.memory).encode();w=len(v.memory[0]);h=len(v.memory)
            x,y=v.position;p=y*w+x;goal=p+v.dx+w*v.dy;d=v.last_move.value if v.moved else (0,0)
            try:
                model=Forest(raw,w,h,goal)
                a,n=model.query(p,p-d[0]-w*d[1],v.fuel_distance,pair[0])
            except Unsupported as exc:
                record.update(status=str(exc),step=t);break
            base,m,ok=inputs(v,pair);coef,mean,scale=ranker()
            z=np.clip((augmented(effects(v,pair),base)-mean)/scale,-8,8)@coef[:-1]+coef[-1]
            walk=int(np.where(ok & (m[:,0]>0),z,-np.inf).argmax())
            field=env._lengths["F"];truth=[]
            for move in MOVES:
                q=destination(env.level.grid,v.position,move)
                truth.append(q is not None and field[q]==v.fuel_distance-1)
            record.update(status="supported",step=t,own=own,walk=walk,legal=legal.tolist(),
                          mass=a.tolist(),counts=n.tolist(),true=truth,slack=v.fuel-v.fuel_distance)
            break
        pair=v.fuel_distance,v.repair_distance;env.step(MOVES[own])
    put(out,encode(record))


def main():
    with ProcessPoolExecutor(2) as pool:list(pool.map(run,range(10000,10300),chunksize=4))
    files=sorted((SURVEY/"uniform-path-pilot").glob("*.json"));assert len(files)==300
    groups={};tallies=Counter();errors=Counter();by_family={}
    for p in files:
        r=json.loads(p.read_bytes());tallies[r["status"]]+=1
        if r["status"]!="supported":continue
        legal=np.array(r["legal"]);truth=np.array(r["true"]);a=np.array(r["mass"]);n=np.array(r["counts"])
        a=a/a.sum();n=n/n.sum()
        for k,q in (("weights",a),("equal",n)):errors[k]+=float(np.square(q[legal]-truth[legal]).sum())
        errors["actions"]+=int(legal.sum())
        choices=dict(w9=r["own"],walk=r["walk"],equal=int(n.argmax()),exact=int(a.argmax()))
        entry=by_family.setdefault(r["family"],Counter());entry["maps"]+=1
        for k,j in choices.items():
            g=groups.setdefault(k,Counter());g["correct"]+=int(truth[j]);entry[k]+=int(truth[j])
            g["gain"]+=int(truth[j] and not truth[r["own"]]);g["loss"]+=int(not truth[j] and truth[r["own"]])
        j,k=choices["exact"],choices["equal"]
        if j!=k and a[j]>a[k]+1e-9:tallies["different_first"]+=1
    from pack_selection_runs import archive
    archive("uniform-path-pilot",files)
    x=groups.get("exact",Counter())
    record=dict(maps=len(files),coverage=tallies,methods=groups,families=by_family,
                brier={k:errors[k]/errors["actions"] for k in ("weights","equal")} if errors["actions"] else {},
                proceed=tallies["supported"]>=30 and tallies["different_first"]>=3 and x["gain"]-x["loss"]>=3,
                plan=digest(HERE/"uniform-tree-path-plan.json"),archive=digest(HERE/"uniform-path-pilot.zip"))
    put(SURVEY/"uniform-path-pilot.json",encode(record));print(record,flush=True)


if __name__=="__main__":main()
