"""Verify the first-refuelling requirement with a fully expanded boolean-state simulator."""
from collections import Counter,deque,defaultdict
import json
import sys
import numpy as np
from audit_fuel_gradient import Board,Trip
from audit_station_capacity import native
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from first_capacity import full,sample
from first_refuel import no_prior_fuel

def exhaustive(b,cap,q):
    reverse=defaultdict(list);winning=set();children={}
    for pos,f,h,e in q:
        for used in (False,True):
            state=(pos,f,h,e,used);edges=[]
            for to in b.table[pos]:
                move=pos!=to;tile=b.tiles[to]
                ff=cap if move and tile=="F" else f-1
                hp=cap if move and tile=="R" else h-e
                later=used or (move and tile=="F")
                if to==b.goal:
                    child=True if later else None
                    if later:winning.add(state)
                elif min(ff,hp)>0:
                    child=(to,ff,hp,1-e,later);reverse[child].append(state)
                else:child=None
                edges.append(child)
            children[state]=edges
    todo=deque(winning)
    while todo:
        for parent in reverse[todo.popleft()]:
            if parent not in winning:winning.add(parent);todo.append(parent)
    def values(s):
        return [s in winning,*[c is True or c in winning for c in children[s]]]
    return np.array([values((*s,False)) for s in q],np.uint8)

def toy():
    rng=np.random.default_rng(29113644);c=Counter()
    for k in range(32):
        w=9;h=7;cap=3+k%3;grid=np.full((h,w),"#","U1")
        grid[1:-1,1:-1]=np.where(rng.random((h-2,w-2))<.22,"#",".")
        labels=rng.choice(np.flatnonzero(grid.ravel()=="."),6,replace=False);grid.ravel()[labels]=list("ABFFRR")
        b=Board(dict(grid=["".join(r) for r in grid],fuel=cap,health=cap))
        q=[(p,f,h,e) for p in b.table if p!=b.goal for f in range(1,cap+1) for h in range(1,cap+1) for e in (0,1)]
        true=exhaustive(b,cap,q);strict=full(b,q,cap);base=native(b,q,cap)[:,1]
        assert np.array_equal(true,strict) and np.all(strict<=base)
        c.update(maps=1,states=len(q),checked=len(q)*9,additional_fail=int((strict<base).sum()))
    return c

def main():
    small=toy();print("tiny",small,flush=True)
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    records=json.loads((SURVEY/"capacity-worlds-audit.json").read_bytes())["records"]
    metrics={};examples=[];truth_checks=0
    for r in records:
        index,t,tag=r["index"],r["step"],r["tag"];row=json.loads(raw[index]);b=Board(row);trip=Trip(b);w=b.width
        log=bytes.fromhex(json.loads((SURVEY/"late-opportunity-data"/f"{index:05}.json").read_bytes())["base"]["actions"])
        prev=trip.p;pf=pr=-1
        for a in log[:t]:
            _,_,_,_,_,pf,pr,_,_=trip.snapshot();prev=trip.p;trip.step(a)
        _,_,_,fuel,hp,fd,rd,_,_=trip.snapshot();m=bytes(trip.memory)
        board=tuple(m[i:i+w].decode() for i in range(0,len(m),w));first=no_prior_fuel(board,(trip.p%w,trip.p//w),fuel)
        if not first:continue
        assert not trip.services["F"]
        true=full(b,[(trip.p,fuel,hp,t%2)],100)[0].astype(bool)[1:]
        legal=np.array(b.table[trip.p])!=trip.p
        assert np.array_equal(true&legal,r["actual"])
        truth_checks+=int(legal.sum())
        votes,stats=sample(m,w,b.height,trip.p,prev,b.goal,fd,rd,pf,pr,fuel,hp)
        assert votes[0].tolist()==r["votes"][0] and stats.tolist()==r["counts"][:3]
        own=r["own"];chosen=[]
        for mode,name in enumerate(("ordinary","required_F")):
            rate=votes[mode,1:]/max(1,votes[mode,0]);best=int(np.where(legal,rate,-1).argmax())
            a=own if votes[mode,0]<2 or rate[best]-rate[own]<.15 else best
            g=metrics.setdefault(tag+"/"+name,Counter())
            g.update(n=1,supported=int(votes[mode,0]>=2),gained=int(true[a] and not true[own]),
                     lost=int(true[own] and not true[a]),changed=int(a!=own),
                     observations_restricted=int((votes[1]!=votes[0]).any()))
            chosen.append(a)
        examples.append(dict(index=index,step=t,tag=tag,own=own,chosen=chosen,votes=votes.tolist()))
    put(SURVEY/"first-capacity-audit.json",encode(dict(toy=small,groups=metrics,true_legal_checks=truth_checks,
              records=examples,plan=digest(HERE/"first-capacity-plan.json"),native=digest(SURVEY/"first_capacity.dll"))))
    print(truth_checks,metrics,flush=True)

if __name__=="__main__":main()
