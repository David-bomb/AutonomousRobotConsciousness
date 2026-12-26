"""Compare matched tree samples against exhaustive physical distances on held and case-control frames."""
from collections import Counter
import json
import sys

import numpy as np

from audit_fuel_gradient import Board, Trip, goal_dist
from prepare_wave3 import HERE, ROOT, SURVEY, digest, encode, put

sys.path.insert(0,str(SURVEY))
from conditioned_trees import sample


def main():
    source=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    tasks=[]
    for path in sorted((SURVEY/"closed-loop-training").glob("*.json")):
        for item in json.loads(path.read_bytes()):
            tasks.append((item["index"],item["t"],"success" if item["success"] else "last_viable"))
    for i in range(0,600,7):
        tasks.append((i,0,"opening_held"))
        tasks.append((i,6,"moving_held"))
    sums={};records=[]
    for index,t,tag in tasks:
        row=json.loads(source[index]);b=Board(row);trip=Trip(b);w,h=b.width,b.height
        prior=json.loads((SURVEY/"late-opportunity-data"/f"{index:05}.json").read_bytes())
        log=bytes.fromhex(prior["base"]["actions"])
        if t>=len(log):continue
        prev=b.start;pf=pr=-1
        for a in log[:t]:
            _,_,_,_,_,pf,pr,_,_=trip.snapshot()
            prev=trip.p;trip.step(a)
        _,_,_,fuel,_,fd,rd,_,_=trip.snapshot()
        args=(w,h,trip.p,prev,b.goal,fd,rd,pf,pr,fuel)
        full,complete,cs=sample(b.tiles.encode(),*args,4)
        d=goal_dist(b)
        truth=np.array([[q!=trip.p,b.lengths["F"][q]<fd,b.lengths["F"][q]==fd,
                         b.lengths["R"][q]<rd,d[q]>fuel-1] for q in b.table[trip.p]])
        if full:
            assert np.all(cs[:,0]==4) and np.all(cs[:,2]==1)
            assert all(np.array_equal(complete[j,:,0]>0,truth[:,0]) and
                       np.array_equal(complete[j,truth[:,0],1:],truth[truth[:,0],1:]) for j in range(2))
        matched,out,stats=sample(bytes(trip.memory),*args,192)
        assert not full or matched
        r=dict(index=index,geometry=row["geometry"],t=t,tag=tag,family=row["family"],is_actual_tree=full,
               ordinary_compatible=matched,stats=stats.tolist(),votes=out.tolist(),truth=truth.astype(int).tolist(),
               incumbent=log[t],actual_exit=d[trip.p],fuel=fuel)
        records.append(r)
        for k,which in enumerate(("independent","exchanges")):
            z=sums.setdefault(tag+"/"+which,Counter())
            z["states"]+=1;z["actual_trees"]+=int(full);z["hypothesis_allowed"]+=int(matched)
            exact=stats[k,2]
            z["at_least_one"]+=int(exact>0);z["at_least_four"]+=int(exact>=4);z["distinct_matches"]+=int(exact)
            if exact:
                mask=out[k,:,0]>0
                assert mask.any() and np.all(mask<=truth[:,0])
                ratings=np.where(mask,out[k,:,1],-1.)
                # Break vote ties in favor of incumbent if it is among maxima.
                own=log[t]
                best=own if ratings[own]==ratings.max() else int(ratings.argmax())
                z["selected_down"]+=int(truth[best,1]);z["wave9_down_same_states"]+=int(truth[own,1])
                z["new_correct"]+=int(truth[best,1] and not truth[own,1])
                z["new_wrong"]+=int(not truth[best,1] and truth[own,1])
    out=dict(registered=digest(HERE/"conditioned-trees-plan.json"),native=digest(SURVEY/"conditioned_trees.dll"),
             groups=sums,records=records)
    put(SURVEY/"conditioned-tree-audit.json",encode(out))
    print({k:dict(v) for k,v in sums.items()},flush=True)


if __name__=="__main__":
    main()
