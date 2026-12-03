"""Check successful probes in the project environment and failed probes even with unlimited time."""
from collections import Counter
import json
import sys
import numpy as np
from paired_exploration import cases
from audit_station_capacity import native
from audit_fuel_gradient import Board
from prepare_wave3 import HERE,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES


def unlimited(boards,initial):
    # At a common state both maps have the same movement table, stocks and next phase.
    # Native masks rule out continuations even when wall collisions are permitted.
    seen=set();front={initial};size=0
    while front:
        current=list(front-seen)
        if not current:break
        seen.update(current);size+=len(current);front=set()
        masks=[native(b,current,100)[:,1,1:] for b in boards]
        for state,common in zip(current,np.bitwise_and(*masks)):
            p,f,h,phase=state
            for a in np.flatnonzero(common):
                b0,b1=boards;q=b0.table[p][a];assert q==b1.table[p][a]
                if q==b0.goal:return True,size
                if (b0.windows[q]!=b1.windows[q] or
                    any(b0.lengths[key][q]!=b1.lengths[key][q] for key in "FR")):return True,size
                moved=p!=q
                stock=100 if moved and b0.tiles[q]=="F" else f-1
                health=100 if moved and b0.tiles[q]=="R" else h-phase
                s=(q,stock,health,1-phase)
                if s not in seen:front.add(s)
    return False,size


def main():
    src=SURVEY/"paired-exploration-audit.json"
    reported={r["pair"]:r for r in json.loads(src.read_bytes())["results"]}
    totals=Counter();results=[]
    for name,rows,history in cases():
        boards=[Board(row) for row in rows];r=reported[name]
        for prefix,record in r["measured"].items():
            t=int(prefix);envs=[env_for(row) for row in rows]
            for a in history[:t]:
                assert envs[0].view==envs[1].view
                for env in envs:env.step(MOVES[a])
            assert envs[0].view==envs[1].view
            e=envs[0];p=e.position[1]*boards[0].width+e.position[0]
            if record["trace"] is None:
                upper,count=unlimited(boards,(p,e.fuel,e.health,e.steps%2))
                totals["negative"]+=1;totals["also_impossible_unlimited"]+=not upper
                results.append(dict(pair=name,t=t,possible_unlimited=upper,searched=count))
                continue
            trace=record["trace"];probe=bytes.fromhex(trace["probe"]);steps=2*t
            for a in probe:
                assert envs[0].view==envs[1].view
                for env in envs:env.step(MOVES[a])
                steps+=2
            v,u=[e.view for e in envs]
            signals={key:getattr(v,key)!=getattr(u,key) for key in ("fuel_distance","repair_distance","window","memory","position","fuel","health")}
            assert any(signals.values()) or all(e.status.name=="SUCCESS" for e in envs)
            for env,suffix,n in zip(envs,trace["suffixes"],trace["steps"]):
                for a in bytes.fromhex(suffix):env.step(MOVES[a]);steps+=1
                assert env.status.name=="SUCCESS" and env.steps==n
            totals["positive"]+=1;totals["replayed_actions"]+=steps
            results.append(dict(pair=name,t=t,signals=signals,steps=steps))
    put(SURVEY/"paired-exploration-independent.json",encode(dict(counts=totals,checks=results,source=digest(src),
        physics=digest(HERE/"verify-wave4/review.py"),unlimited=digest(SURVEY/"station_capacity.dll"))))
    print(totals,flush=True)


if __name__=="__main__":main()
