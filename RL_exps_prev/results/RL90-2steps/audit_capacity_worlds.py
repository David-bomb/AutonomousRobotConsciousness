"""Compare hypothetical-map capacity votes against independently computed factual training labels."""
from collections import Counter
import json
import sys
import numpy as np
from audit_fuel_gradient import Board,Trip
from audit_station_capacity import native
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from capacity_worlds import DELAYS,library,sample,ratings

def main():
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    frames=json.loads((SURVEY/"conditioned-tree-audit.json").read_bytes())["records"]
    groups={};records=[];checks=0
    for rec in frames:
        index,t,tag=rec["index"],rec["t"],rec["tag"]
        row=json.loads(raw[index]);b=Board(row);trip=Trip(b);w=b.width
        log=bytes.fromhex(json.loads((SURVEY/"late-opportunity-data"/f"{index:05}.json").read_bytes())["base"]["actions"])
        prev=trip.p;pf=pr=-1
        for a in log[:t]:
            _,_,_,_,_,pf,pr,_,_=trip.snapshot();prev=trip.p;trip.step(a)
        _,_,_,fuel,hp,fd,rd,_,_=trip.snapshot();memory=bytes(trip.memory)
        legal=np.array(b.table[trip.p])!=trip.p;own=log[t]
        states=[(trip.p,fuel-d,hp-d//2,phase) for d in DELAYS for phase in (0,1)]
        actions=native(b,states,100)[:,1,1:].reshape(6,2,8).astype(bool)&legal
        expected=np.column_stack([actions.any(axis=2).sum(axis=1),actions.sum(axis=1)])
        full=np.zeros((6,9),float)
        assert library().capacity_full(b.tiles.encode(),w,b.height,trip.p,b.goal,fuel,hp,full)==1
        assert np.array_equal(expected,full)
        checks+=int(legal.sum())*len(DELAYS)*2
        true=actions[0,t%2]
        votes,stats=sample(memory,w,b.height,trip.p,prev,b.goal,fd,rd,pf,pr,fuel,hp)
        moves=[]
        for name,score in zip(("no_delay","combined_delay"),ratings(votes)):
            best=np.where(legal,score,-1).argmax()
            chosen=own if not legal[own] or score[best]-score[own]<.15 or votes[0,0]<2 else int(best)
            g=groups.setdefault(tag+"/"+name,Counter())
            g.update(states=1,permitted=int(legal[own]),supported=int(votes[0,0]>=2),
                     parent_viable=int(true[own]),chosen_viable=int(true[chosen]),
                     gained=int(true[chosen] and not true[own]),lost=int(true[own] and not true[chosen]),
                     changed=int(chosen!=own))
            moves.append(chosen)
        records.append(dict(index=index,step=t,tag=tag,own=own,chosen=moves,actual=true.tolist(),counts=stats.tolist(),votes=votes.tolist()))
    put(SURVEY/"capacity-worlds-audit.json",encode(dict(plan=digest(HERE/"capacity-worlds-plan.json"),
        native=digest(SURVEY/"capacity_worlds.dll"),legal_phase_delay_checks=checks,groups=groups,records=records)))
    print(checks,groups,flush=True)

if __name__=="__main__":main()
