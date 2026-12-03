"""Share identical physical prefixes across training configurations without changing their rollouts."""
from copy import copy
import json
import os
from composed import correction,late_scores
from maze.environment import Status
from policy import MOVES


def clone(env):
    other=copy(env);other._memory=copy(env._memory)
    return other


def drive(env,row,ids,method,params,score,folder,guard=None):
    pending=[i for i in ids if folder is None or not (folder/f'{row["name"]}.{i}.json').exists()]
    first={i:None for i in pending};stack=[(env,(None,None),bytearray(),pending)] if pending else []
    results={}
    while stack:
        env,pair,log,active=stack.pop()
        while env.status==Status.RUNNING:
            v=env.view;groups={};final={}
            for i in active:
                if method in ("lattice","fuel-gradient","walk-grammar","budget-risk","exit-distribution","first-refuel","origin-policy","mixed-budget","capacity-policy","capacity-causal","observable-lookahead","early-probe","density-worlds","sequential-returns","pocket-policy","early-pocket","fuel-repair-bridge","necessary-order","credit-return","exit-frontier","combined-credit"):
                    q,late=score(v,pair,params[i])
                    if guard:q=guard(v,pair,q)
                    if late and first[i] is None:first[i]=env.steps
                    groups.setdefault(int(q.argmax()),[]).append(i)
                    continue
                mode=params[i][1] if method=="composed" else 1
                if mode not in final:
                    q=late_scores(v,pair,mode)
                    if q is not None:
                        q=correction().adjust(v,pair,q,True)
                        if guard:q=guard(v,pair,q)
                    final[mode]=None if q is None else int(q.argmax())
                a=final[mode]
                if a is None:
                    q,moved_to_late=score(v,pair,params[i]);assert not moved_to_late
                    if guard:q=guard(v,pair,q)
                    a=int(q.argmax())
                elif first[i] is None:first[i]=env.steps
                groups.setdefault(a,[]).append(i)
            next_pair=v.fuel_distance,v.repair_distance
            branches=list(groups.items())
            for a,other_ids in branches[1:]:
                split=clone(env);split.step(MOVES[a])
                saved=log.copy();saved.append(a);stack.append((split,next_pair,saved,other_ids))
            a,active=branches[0];env.step(MOVES[a]);log.append(a);pair=next_pair
        for i in active:
            result=dict(id=row["name"],geometry=row["geometry"],tier=row["tier"],config=i,
                outcome=env.status.name,steps=env.steps,activated=first[i],refuels=env.refuels,
                repairs=env.repairs,actions=log.hex())
            results[i]=result
            if folder is None:
                continue
            path=folder/f'{row["name"]}.{i}.json';tmp=path.with_suffix(f".{os.getpid()}.partial")
            tmp.write_text(json.dumps(result,separators=(",",":")),encoding="utf8");tmp.replace(path)
    return results
