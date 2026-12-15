"""Compare gauge-only and origin-conditioned votes at the same physical decision points."""
from collections import Counter
import json
import sys
import numpy as np

from audit_fuel_gradient import Board,Trip
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from first_refuel import no_prior_fuel
from origin_samples import sample


def main():
    source=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    frames=json.loads((SURVEY/"conditioned-tree-audit.json").read_bytes())["records"]
    metrics={}
    records=[]
    for rec in frames:
        i,t,tag=rec["index"],rec["t"],rec["tag"]
        row=json.loads(source[i]);b=Board(row);trip=Trip(b);w=b.width
        log=bytes.fromhex(json.loads((SURVEY/"late-opportunity-data"/f"{i:05}.json").read_bytes())["base"]["actions"])
        prev=trip.p;pf=pr=-1
        for a in log[:t]:
            _,_,_,_,_,pf,pr,_,_=trip.snapshot()
            prev=trip.p;trip.step(a)
        _,_,_,fuel,health,fd,rd,_,_=trip.snapshot()
        memory=bytes(trip.memory)
        visible=tuple(memory[j:j+w].decode() for j in range(0,len(memory),w))
        if not no_prior_fuel(visible,(trip.p%w,trip.p//w),fuel):continue
        assert not trip.services["F"]
        ok,out,stats=sample(memory,w,b.height,trip.p,prev,b.goal,fd,rd,pf,pr,fuel,health)
        assert 0<=stats[2]<=stats[1]
        own=log[t]
        truth=np.array([b.lengths["F"][q] for q in b.table[trip.p]])
        legal=np.array([q!=trip.p for q in b.table[trip.p]])
        choices=[]
        for m,name in enumerate(("gauge","origin","origin-weighted")):
            vote=out[m,:,1].copy()
            if fuel-fd==1:vote+=out[m,:,2]
            mask=out[m,:,0]>0
            assert np.all(mask<=legal)
            chosen=own
            if mask.any():
                vote[~mask]=-1.
                chosen=own if vote[own]==vote.max() else int(vote.argmax())
            choices.append(chosen)
            z=metrics.setdefault(tag+"/"+name,Counter())
            z.update(frames=1,possible=int(ok),supported=int(mask.any()),parent_down=int(truth[own]<fd),
                     selected_down=int(truth[chosen]<fd),same=int(own==chosen),
                     net_budget_rescues=int(truth[own]>fuel-1 and truth[chosen]<=fuel-1),
                     net_budget_losses=int(truth[own]<=fuel-1 and truth[chosen]>fuel-1))
            if stats[2]:
                z.update(common=1,common_down=int(truth[chosen]<fd),common_safe=int(truth[chosen]<=fuel-1),
                         common_parent_down=int(truth[own]<fd),common_parent_safe=int(truth[own]<=fuel-1))
        records.append(dict(index=i,step=t,tag=tag,statistics=stats.tolist(),choices=choices,incumbent=own,
                            fuel=fuel,distance=fd,actual_next=truth.tolist()))
    report=dict(plan=digest(HERE/"origin-witness-plan.json"),source=digest(SURVEY/"origin_samples.cpp"),
                native=digest(SURVEY/"origin_samples.dll"),groups=metrics,states=records)
    put(SURVEY/"origin-samples-audit.json",encode(report))
    print({k:dict(v) for k,v in metrics.items()},flush=True)


if __name__=="__main__":main()
