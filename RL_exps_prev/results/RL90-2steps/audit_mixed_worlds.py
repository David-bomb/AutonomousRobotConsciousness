"""Audit full-board answers and compare matched successor votes in genuine public states."""
from collections import Counter
import json
import sys
import numpy as np

from audit_fuel_gradient import Board,Trip,goal_dist
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from first_refuel import no_prior_fuel
from mixed_worlds import library,sample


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
        opened=tuple(memory[i:i+w].decode() for i in range(0,len(memory),w))
        first=no_prior_fuel(opened,(trip.p%w,trip.p//w),fuel)
        actual=np.zeros((8,6),float);goal=goal_dist(b)
        for a,q in enumerate(b.table[trip.p]):
            if q==trip.p:continue
            f,r=b.lengths["F"][q],b.lengths["R"][q]
            remaining=100 if b.tiles[q]=="F" else fuel-1
            repair=200 if b.tiles[q]=="R" else 2*hp-1
            bad_f=q!=b.goal and (remaining<=0 or min(f,goal[q])>remaining)
            bad_r=q!=b.goal and min(r,goal[q])>repair
            actual[a]=[1,f<fd,f==fd,r<rd,bad_f,bad_f or bad_r]
        native=np.zeros((8,6),float)
        assert library().mixed_full(b.tiles.encode(),w,b.height,trip.p,b.goal,fuel,hp,native)==1
        assert np.array_equal(native,actual)
        checks+=int(actual[:,0].sum())
        votes,stats=sample(memory,w,b.height,trip.p,prev,b.goal,fd,rd,pf,pr,fuel,hp,first)
        assert np.all(stats[:,2]<=stats[:,1]) and np.all(stats[:,3]<=stats[:,2])
        own=log[t];legal=actual[:,0].astype(bool)
        measurements=[]
        for m,name in enumerate(("plain","guided","plain-origin","guided-origin")):
            mask=votes[m,:,0]>0
            assert not mask.any() or np.array_equal(mask,legal)
            chosen=own;down=own
            if mask.any():
                risk=np.where(mask,votes[m,:,5],2.)
                chosen=own if risk[own]==risk.min() else int(risk.argmin())
                rating=np.where(mask,votes[m,:,1]+(votes[m,:,2] if fuel-fd==1 else 0),-1.)
                down=own if rating[own]==rating.max() else int(rating.argmax())
            measurements.append([chosen,down])
            for prefix in (tag,tag+("/non-tree" if not rec["is_actual_tree"] else "/tree")):
                z=groups.setdefault(prefix+"/"+name,Counter())
                z.update(states=1,supported=int(mask.any()),distinct=int(stats[m%2,2 if m<2 else 3]),
                         bad_parent=int(actual[own,5]),bad_selected=int(actual[chosen,5]),
                         rescued=int(actual[own,5] and not actual[chosen,5]),lost=int(actual[chosen,5] and not actual[own,5]),
                         action_down=int(actual[down,1]),parent_down=int(actual[own,1]))
                if mask.any():
                    z["action_count"]+=int(mask.sum())
                    z["squared_error_sum"]+=float(((votes[m,mask,5]-actual[mask,5])**2).sum())
        records.append(dict(index=index,step=t,tag=tag,real_family=row["family"],ordinary_first=first,
                            incumbent=own,fuel=fuel,dF=fd,stats=stats.tolist(),decisions=measurements,
                            truths=actual.astype(int).tolist(),votes=votes.tolist()))
    report=dict(plan=digest(HERE/"mixed-worlds-plan.json"),source=digest(SURVEY/"mixed_worlds.cpp"),
                native=digest(SURVEY/"mixed_worlds.dll"),complete_legal_actions=checks,groups=groups,records=records)
    put(SURVEY/"mixed-worlds-audit.json",encode(report))
    print(checks,{k:dict(v) for k,v in groups.items() if k.count("/")==1},flush=True)


if __name__=="__main__":main()
