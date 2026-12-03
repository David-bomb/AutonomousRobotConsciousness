"""Test joint service-range tree probabilities at ordinary W9 forks on independent spatial maps."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
from closed_branch_pilot import source
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES,Status
from fuel_repair_bridge import probability
from global_atlas import parent
from joint_tree_gauges import query,Unsupported
from maze.grid import destination


def collect(i):
    import torch
    torch.set_num_threads(1)
    root=SURVEY/"joint-tree-pilot";root.mkdir(exist_ok=True);path=root/f"{i:05}.json"
    if path.is_file():return
    row=json.loads(source()[i]);env=env_for(row);pair=(None,None);chosen=None
    record=dict(index=i,geometry=row["geometry"],status="no pre-F fork")
    for t in range(128):
        if env.status!=Status.RUNNING or env.refuels:break
        v=env.view;own=int(parent().adjust(v,pair).argmax());slack=v.fuel-v.fuel_distance
        legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
        if 0<=slack<=8 and legal.sum()>1 and min(v.fuel_distance,v.repair_distance)>0:
            rank=probability(v,pair)
            wdir=int(np.where(legal,rank,-np.inf).argmax())
            priority=(wdir!=own,slack<=3,-t)
            if chosen is None or priority>chosen[0]:
                chosen=(priority,v,pair,own,legal,rank,wdir,t)
        pair=(v.fuel_distance,v.repair_distance);env.step(MOVES[own])
    if chosen is not None:
        _,v,pair,own,legal,rank,wdir,t=chosen;w=len(v.memory[0]);h=len(v.memory)
        p=v.position[1]*w+v.position[0];dx,dy=v.last_move.value if v.moved else (0,0)
        now=(v.fuel_distance,v.repair_distance)
        record.update(step=t,own=own,grammar=wdir,slack=v.fuel-now[0],now=now,old=pair)
        try:
            m,q,mf,f,counts=query("".join(v.memory).encode(),w,h,p+v.dx+w*v.dy,p,p-dx-w*dy,now,pair)
            if m<=1e-12:raise Unsupported("zero or numerically negligible evidence")
            q=q/m;f=f/mf
            assert (q>=-1e-8).all() and (q<=1+1e-8).all() and (q[:,~legal]<1e-8).all()
            truth=np.zeros((2,8),bool)
            for a,move in enumerate(MOVES):
                nxt=destination(env.level.grid,v.position,move)
                if nxt is not None:
                    truth[:,a]=[env._lengths[s][nxt]==d-1 for s,d in zip("FR",now)]
            record.update(status="supported",mass=m,paths=counts,joint=q.tolist(),fuel=f.tolist(),
                          legal=legal.tolist(),true=truth.tolist(),walk_probability=rank.tolist())
        except Unsupported as e:record["status"]=str(e)
    put(path,encode(record))


def summarize():
    files=sorted((SURVEY/"joint-tree-pilot").glob("*.json"));assert len(files)==400
    cases=Counter();wins=Counter();squares=Counter();diff=Counter();legal_n=0
    for file in files:
        r=json.loads(file.read_bytes());cases[r["status"]]+=1
        if r["status"]!="supported":continue
        t=np.array(r["true"]);legal=np.array(r["legal"]);q=np.array(r["joint"]);one=np.array(r["fuel"])
        a=int(np.where(legal,q[0],-np.inf).argmax());b=int(np.where(legal,one,-np.inf).argmax())
        ar=int(np.where(legal,q[1],-np.inf).argmax())
        for k,d in (("joint",a),("one",b),("grammar",r["grammar"]),("w9",r["own"])):
            wins[k]+=int(t[0,d])
        wins["joint_R"]+=int(t[1,ar]);legal_n+=int(legal.sum())
        diff["strict_joint_vs_one"]+=int(a!=b and q[0,a]>q[0,b]+1e-8)
        diff["joint_over_grammar"]+=int(t[0,a])-int(t[0,r["grammar"]])
        for k,values,y in (("joint",q[0],t[0]),("one",one,t[0]),("grammar",np.array(r["walk_probability"]),t[0]),
                           ("R",q[1],t[1]),("both",q[2],t.all(0))):
            squares[k]+=float(np.square(values[legal]-y[legal]).sum())
    brier={k:v/legal_n for k,v in squares.items()} if legal_n else {}
    proceed=(cases["supported"]>=24 and diff["strict_joint_vs_one"]>=3 and
             (diff["joint_over_grammar"]>0 or brier["grammar"]-brier["joint"]>=.01))
    from pack_selection_runs import archive
    archive("joint-tree-pilot",files)
    out=dict(maps=400,coverage=cases,wins=wins,compared_actions=legal_n,brier=brier,differences=diff,proceed=proceed,
             archive=digest(HERE/"joint-tree-pilot.zip"),plan=digest(HERE/"joint-tree-gauges-plan.json"))
    put(SURVEY/"joint-tree-pilot.json",encode(out));print(out,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(2) as pool:
        for j,_ in enumerate(pool.map(collect,range(10300,10700),chunksize=3)):
            if j%100==99:print(j+1,flush=True)
    summarize()
