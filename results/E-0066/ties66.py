"""S02 exact tie-order intervention. Save the two decisions at the first divergence."""
import hashlib
import json
import multiprocessing as mp
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from actor66 import Orbit,initial,np
from common66 import RUNS,bank,begin,read,setup,record
from evaluate66 import fold,ride


class Observer:
    def __init__(self,orbit):
        self.orbit=orbit
        self.sequence=[]

    @property
    def calls(self):return self.orbit.calls

    def combined(self,v,frames):
        z=self.orbit.combined(v,frames)
        self.sequence.append((v,z))
        return z


def job(spec):
    row,engine=spec;net=initial();out={}
    orbit=Orbit(net,engine)
    out[f"{engine}-C4"]=ride(row,orbit,range(4),0)
    orbit=Orbit(net,engine)
    base_states=None;base_result=None
    for order in range(8):
        trace=Observer(orbit)
        rec=ride(row,trace,range(8),order)
        rec["first_divergence"]=None
        if order==0:
            base_states=trace.sequence;base_result=rec
        elif rec["moves"]!=base_result["moves"]:
            j=next(i for i,(a,b) in enumerate(zip(rec["moves"],base_result["moves"])) if a!=b)
            reference_v,x=base_states[j];other_v,y=trace.sequence[j]
            a,b=int(base_result["moves"][j]),int(rec["moves"][j])
            assert reference_v==other_v and np.array_equal(x,y) and x[a]==x[b]==x.max()
            rec["first_divergence"]=dict(step_zero_based=j,base=a,changed=b,order=order,
                     maxima=np.flatnonzero(x==x.max()).tolist(),logits=x.tolist(),
                     logits_sha256=hashlib.sha256(x.astype("<f8").tobytes()).hexdigest())
        out[f"{engine}-D4-h{order}"]=rec
    return out


if __name__=="__main__":
    assert read(RUNS/"S01/summary.json")["G-g0"]["score"]==63
    out=begin("S02",["ties66.py","evaluate66.py"])
    rows=bank("dev")
    with mp.get_context("spawn").Pool(3,initializer=setup) as pool:
        for i,bundle in enumerate(pool.imap_unordered(job,[(r,e) for e in "IG" for r in rows]),1):
            for key,rec in bundle.items():record(out/f"{key}.jsonl",rec)
            if i%50==0:print("S02",i,200,flush=True)
    fold(out)
