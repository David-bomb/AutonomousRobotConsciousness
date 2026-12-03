"""Measure the complete physical value of four single-step resource-feasibility teachers."""
import argparse
import json

import numpy as np
import torch

from budget_risk import routes
from clone_wave4 import HERE, MOVES, SOURCE, env_for
from closed_loop_proof import ranges
from global_atlas import parent
from grouped_search import clone
from late_opportunities import advance, Status
from maze.grid import destination, wave


def collect(i,row):
    initial=env_for(row)
    grid=initial.level.grid;fields=initial._lengths;goal=initial.level.goal
    bdistance={p:d for p,d,_ in wave(grid,[goal])}
    records={};changes=[[] for _ in range(5)]
    pending=[(initial,(None,None),bytearray(),list(range(5)))]
    while pending:
        env,pair,actions,ids=pending.pop()
        while env.status==Status.RUNNING:
            v=env.view;rank=parent().adjust(v,pair);own=int(rank.argmax())
            points=[destination(grid,v.position,m) for m in MOVES]
            legal=np.array([p is not None for p in points])
            olddx,olddy=v.last_move.value if v.moved else (0,0)
            previous=(v.position[0]-olddx,v.position[1]-olddy)
            cache={}

            def facts(arm,a):
                key=(arm,a)
                if key in cache:return cache[key]
                q=points[a] or v.position
                tile=grid[q[1]][q[0]]
                fuel=100 if legal[a] and tile=="F" else v.fuel-1
                repair=200 if legal[a] and tile=="R" else 2*v.health-1
                fd,rd=fields["F"][q],fields["R"][q];distance=bdistance[q]
                service_misses = fd>fuel or rd>repair
                if service_misses:
                    if arm==3:
                        sf,sr,_=ranges(v.memory,v.position,previous,q,goal,
                                       (v.fuel_distance,v.repair_distance),pair)
                        assert fd in sf and rd in sr
                        fd,rd=min(sf),min(sr)
                    elif arm in (2,4):
                        k=0 if arm==2 else 3
                        est=routes(v.memory,v.position,goal)[:,k]
                        distance=float(est[a]) if legal[a] else float(est[legal].min()+1)
                dead=q!=goal and (fuel<=0 or (distance>fuel and fd>fuel) or
                                    (distance>repair and rd>repair))
                recorded_f,recorded_r=(None,None) if arm==3 and not service_misses else (int(fd),int(rd))
                recorded_b=None if arm in (2,4) and not service_misses else float(distance)
                cache[key]=(bool(dead),[fuel,repair,recorded_f,recorded_r,recorded_b])
                return cache[key]

            branches={}
            for arm in ids:
                chosen=own
                if arm and facts(arm,own)[0]:
                    retained=[a for a in np.flatnonzero(legal) if not facts(arm,int(a))[0]]
                    if retained:
                        chosen=int(max(retained,key=lambda a:rank[a]))
                        changes[arm].append([env.steps,own,chosen,facts(arm,own)[1],facts(arm,chosen)[1]])
                branches.setdefault(chosen,[]).append(arm)
            groups=list(branches.items())
            for a,others in groups[1:]:
                alt=clone(env);old=advance(alt,a);path=actions.copy();path.append(a)
                pending.append((alt,old,path,others))
            a,ids=groups[0];actions.append(a);pair=advance(env,a)
        for k in ids:
            records[k]=dict(actions=actions.hex(),outcome=env.status.name,repairs=env.repairs,
                            refuels=env.refuels,changes=changes[k])
    base=json.loads((HERE/"late-opportunity-data"/f"{i:05}.json").read_bytes())["base"]
    assert all(base[n]==records[0][n] for n in ("outcome","actions"))
    if base["outcome"]=="SUCCESS":
        assert all(records[k]["actions"]==base["actions"] and not records[k]["changes"] for k in (1,2,3))
    return dict(index=i,geometry=row["geometry"],arms=records)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("begin",type=int);parser.add_argument("end",type=int)
    args=parser.parse_args();assert 0<=args.begin<args.end<=600
    torch.set_num_threads(1);raw=SOURCE.read_bytes().splitlines();out=HERE/"budget-oracle-trip-data";out.mkdir(exist_ok=True)
    for i in range(args.begin,args.end):
        path=out/f"{i:05}.json"
        if not path.exists():
            tmp=path.with_suffix(".partial")
            tmp.write_text(json.dumps(collect(i,json.loads(raw[i])),separators=(",",":")),encoding="utf8")
            tmp.replace(path)
        if (i+1-args.begin)%50==0:print(i+1,flush=True)
