"""Physically follow the promised F-to-R construction under both possible damage phases."""
from collections import Counter
import json
from closed_branch_pilot import source
from audit_fuel_gradient import Board,Trip
from prepare_wave3 import HERE,SURVEY,digest,encode,put


def descent(b,p,kind):
    field=b.lengths[kind];seq=[]
    while field[p]:
        a=next(j for j,q in enumerate(b.table[p]) if field[q]==field[p]-1)
        seq.append(a);p=b.table[p][a]
    return seq


def main():
    total=Counter();by={};files=[];undo=(2,3,0,1,6,7,4,5)
    for i in range(600):
        name=f"{i:05}.json";path=SURVEY/"fuel-bridge-witnesses"/name;path.parent.mkdir(exist_ok=True)
        row=json.loads(source()[i]);r=json.loads((SURVEY/"late-opportunity-data"/name).read_bytes())
        assert row["geometry"]==r["geometry"]
        b=Board(row);real=Trip(b);examples=[];k=Counter()
        for action in bytes.fromhex(r["base"]["actions"]):
            if real.services["F"]:break
            p=real.p;df,dr=b.lengths["F"][p],b.lengths["R"][p]
            k["pre_F_states"]+=1
            if 0<df<=real.f and 2*real.h-1>=2*df+dr and df+dr<100:
                outward=descent(b,p,"F");legs=outward+[undo[a] for a in reversed(outward)]+descent(b,p,"R")
                assert len(legs)==2*df+dr
                summary=[]
                for phase in (0,1):
                    t=Trip(b);t.p=p;t.f=real.f;t.h=real.h;t.n=phase
                    repaired=False
                    for j,a in enumerate(legs):
                        t.step(a)
                        assert t.status in ("RUNNING","SUCCESS")
                        if j==df-1:assert t.services["F"] or t.status=="SUCCESS"
                        if j>=df and b.tiles[t.p]=="R":repaired=True
                        if t.status=="SUCCESS":break
                    assert repaired or t.status=="SUCCESS"
                    summary.append([t.status,t.n-phase,t.f,t.h]);k["witness_actions"]+=t.n-phase
                examples.append(dict(step=real.n,p=p,f=real.f,h=real.h,df=df,dr=dr,actions=bytes(legs).hex(),phases=summary))
                k["certified_states"]+=1
                k["tight_fuel"]+=int(real.f-df<=8)
            real.step(action)
        k["maps"]=1;k["with_certificate"]=int(bool(examples));total.update(k)
        by.setdefault(row["tier"],Counter()).update(k)
        put(path,encode(dict(geometry=row["geometry"],examples=examples)));files.append(path)
    from pack_selection_runs import archive
    archive("fuel-repair-bridge-witnesses",files)
    put(SURVEY/"fuel-repair-bridge-audit.json",encode(dict(total=total,by_tier=by,plan=digest(HERE/"fuel-repair-bridge-plan.json"),
                                                       archive=digest(HERE/"fuel-repair-bridge-witnesses.zip"))))
    print(total,flush=True)


if __name__=="__main__":main()
