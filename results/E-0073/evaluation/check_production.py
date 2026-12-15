"""Compare the registered CG00 DLL, primary seed records and unconditional exact oracle."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from math import exp,isclose
from pathlib import Path
import sys
import numpy as np
from growth_oracle import Rectangle

HERE=Path(__file__).resolve().parent
BR=HERE.parent
sys.path.insert(0,str(BR))
from sampler import population


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def audit():
    exact=read(HERE/"CG00-independent.json")
    author=read(BR/"runs/CG00/result.json")
    rect=Rectangle(3,2)
    edges=np.asarray(rect.edges,np.int32)
    assert exact["edge_order"]==author["edges"]==edges.tolist()
    labels=dict(free="empty",one="one_open_one_wall",two="two_open_one_wall",cycle="mandatory_square",cut="isolated_corner")
    out={}
    populations=dead=0
    worst=0.
    for record in author["results"]:
        alpha=F(record["mode"])
        name=record["panel"]
        truth=exact["growth"][record["mode"]]["panels"][labels[name]]
        z=F(truth["mass"])
        theory={int(t):F(p) for t,p in truth["posterior"].items()}
        auth=record["truth"]
        assert F(auth["mass"])==z and record["proposal"]==auth
        if theory:
            assert {int(t):F(p) for t,p in auth["trees"].items()}==theory
            assert F(auth["first_east"])==F(truth["first_from_corner"].get("1","0"))
        o,f=truth["open_mask"],truth["wall_mask"]
        kinds=np.array([1 if (o>>i)&1 else -1 if (f>>i)&1 else 0 for i in range(len(edges))],np.int32)
        estimates={}
        for arm in "GU":
            law=theory if arm=="G" or not theory else {k:F(1,len(theory)) for k in theory}
            if not law:
                _,ws,diag=population(rect.n,edges,kinds,arm,7300,float(alpha))
                assert not diag["alive"] and not ws.any()
                continue
            outcomes=Counter()
            killed=0
            raw=read(BR/"runs/CG00"/f"{name}-{alpha.numerator}-{arm}.json")
            assert len(raw)==512
            for i,rec in enumerate(raw):
                seed=int(np.random.SeedSequence([7300,int(alpha*100),list(labels).index(name),i]).generate_state(1)[0])
                assert rec["seed"]==seed
                trees,weights,diag=population(rect.n,edges,kinds,arm,seed,float(alpha))
                assert all(diag[k]==rec[k] for k in diag)
                populations+=1
                if not diag["alive"]:
                    assert not weights.any()
                    killed+=1
                    continue
                total=exp(diag["log_mass"]) if arm=="G" else 1.
                assert np.isclose(weights.sum(),1) and np.all(weights>=0)
                assert isclose(diag["final_ess"],1/np.square(weights).sum(),rel_tol=1e-10)
                assert 1<=diag["ancestors"]<=8 and 0<diag["max_weight"]<=1+1e-12
                for route,wt in zip(trees,weights):
                    if wt==0:
                        continue
                    mask=sum(1<<j for j,flag in enumerate(route) if flag)
                    assert mask in law
                    outcomes[mask]+=total*wt/512
            mass=sum(outcomes.values())
            err=max(abs(outcomes[k]/mass-float(v)) for k,v in law.items())
            expected=float(z if arm=="G" else 1)
            dz=abs(mass-expected)
            assert isclose(mass,record[arm]["estimated_mass"],abs_tol=1e-11)
            assert isclose(err,record[arm]["max_distribution_error"],abs_tol=1e-11)
            assert max(err,dz)<=.08
            dead+=killed
            worst=max(worst,err,dz)
            estimates[arm]=dict(evidence=mass,expected=expected,posterior_max_error=err,dead=killed)
        out[record["mode"]+" "+name]=estimates
    assert len(out)==10 and isclose(worst,author["maximum_error"],abs_tol=1e-11)
    r=dict(canonical_panels=10,production_populations_reconciled=populations,killed_populations=dead,
           impossible_panels_both_arms=True,max_error=worst,panels=out,
           pins={s:sha(BR/s) for s in ("growth.cpp","growth73.dll","sampler.py","exact73.py","protocol.md","runs/CG00/result.json")},
           independent_oracle_sha256=sha(HERE/"CG00-independent.json"))
    with (HERE/"CG00-production.json").open("x",encoding="utf-8") as file:
        json.dump(r,file,indent=2)
        file.write("\n")
    print(json.dumps({k:v for k,v in r.items() if not isinstance(v,dict)}))

if __name__=="__main__":
    audit()
