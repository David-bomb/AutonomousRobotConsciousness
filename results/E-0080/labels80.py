"""Физические ветви L01; послешаговые сведения доступны только измерителю."""
from collections import Counter
import copy
from dataclasses import asdict
import numpy as np
from store80 import (HERE,ROUTES,BlindView,MOVES,Status,env_for,rows,split,start,end,append,write)
from sensor_policy import OFF,geometry,legal

def physical_state(env):
    return (env.position,env.fuel,env.health,env.steps,env.last_move,env.moved,env.status,
            env.refuels,env.repairs,env._memory.grid,env.view)

def make_split(tag,cases,witnesses):
    raw,readings,kind,moves,labels,groups,root_ids=[],[],[],[],[],[],[]
    counters=Counter()
    for group,case in enumerate(cases):
        env=env_for(case)
        path=witnesses[case["name"]]
        stops=set(np.linspace(0,len(path)-2,min(6,len(path)-1)).round().astype(int))
        for t,(p,q) in enumerate(zip(path,path[1:])):
            assert env.position==tuple(p) and env.status is Status.RUNNING
            if t in stops:
                v=BlindView.observe(env.view)
                orig=physical_state(env)
                ds=[v.fuel_distance,v.repair_distance]
                ids=legal(v)
                mask=[0,0]
                outcomes=[]
                for a in ids:
                    # Единственные изменяемые при step объекты — Environment и CellMemory.
                    # Карта и grid памяти — tuple строк, словари сервисов и длин только читаются.
                    fork=copy.copy(env)
                    fork._memory=copy.copy(env._memory)
                    assert physical_state(fork)==orig
                    nxt=fork.step(MOVES[a])
                    assert nxt.moved and physical_state(env)==orig
                    following=[nxt.fuel_distance,nxt.repair_distance]
                    for k in range(2):
                        if ds[k] is not None and ds[k]>0 and following[k]==ds[k]-1:
                            mask[k]|=1<<a
                    outcomes.append(dict(action=a,position=nxt.position,distances=following,status=fork.status.name))
                root=counters["roots"]
                r=dict(root=root,group=group,name=case["name"],t=t,position=v.position,distances=ds,
                    fuel=env.fuel,health=env.health,memory=v.memory,window=v.window,dx=v.dx,dy=v.dy,
                    last_move=MOVES.index(v.last_move) if v.last_move is not None else None,moved=v.moved,
                    legal=ids,branches=outcomes,masks=mask)
                append(HERE/("L01-"+tag+"-roots.jsonl"),r)
                g=geometry(v)
                for k in range(2):
                    if ds[k] is None or ds[k]==0:
                        assert mask[k]==0
                        continue
                    assert mask[k]
                    raw.append(g[k]); readings.append([-1 if val is None else val for val in ds])
                    kind.append(k); moves.append(sum(1<<j for j in ids)); labels.append(mask[k]-1)
                    groups.append(group); root_ids.append(root)
                    counters["examples"]+=1
                    counters["multi"]+=mask[k].bit_count()>1
                counters["roots"]+=1
                counters["branches"]+=len(outcomes)
            a=OFF.index((q[0]-p[0],q[1]-p[1]))
            env.step(MOVES[a])
        assert env.status is Status.SUCCESS
    with (HERE/("L01-"+tag+".npz")).open("xb") as f:
        np.savez_compressed(f,raw=np.stack(raw),readings=np.asarray(readings,np.float32),
            kind=np.array(kind),moves=np.array(moves),labels=np.array(labels),groups=np.array(groups),
            roots=np.array(root_ids))
    return dict(counters)

def main():
    clock=start("L01")
    bank=split()
    ids={k:[r["name"] for r in v] for k,v in bank.items()}
    write(HERE/"L01-split.json",ids)
    witnesses={r["name"]:r["path"] for r in rows(ROUTES)}
    stats={}
    for tag in ("fit","held"):
        stats[tag]=make_split(tag,bank[tag],witnesses)
        print(tag,stats[tag],flush=True)
    end("L01",clock,stats)

if __name__=="__main__":
    main()

