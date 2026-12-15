"""Check public path supports against true downhill moves and independent shortest-path counts."""
from collections import Counter
import ctypes as ct
import json
import sys
import numpy as np
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(HERE/"verify-wave4"))
from review import Board,Trip


def main():
    dll=SURVEY/"fuel_walks.dll";fn=ct.CDLL(str(dll)).fuel_walks
    fn.argtypes=[ct.c_char_p]+[ct.c_int]*8+[np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")]
    fn.restype=ct.c_int
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    counts=Counter();err=0.
    for i in range(240):
        row=json.loads(raw[i]);board=Board(row);trip=Trip(board)
        record=json.loads((SURVEY/"late-opportunity-data"/f"{i:05}.json").read_bytes())
        trace=bytes.fromhex(record["base"]["actions"])
        d=board.lengths["F"];nr={}
        for p in sorted(d,key=d.get):
            nr[p]=1 if not d[p] else sum(nr[q] for q in board.table[p] if d[q]==d[p]-1)
        samples={0,1,3,8,len(trace)//2}
        if record["first_irreversible"] is not None:samples.add(record["first_irreversible"])
        prev=trip.p;pf=pr=-1
        for j,a in enumerate(trace):
            trip.snapshot()
            p=trip.p;fd=d[p];rd=board.lengths["R"][p]
            if j in samples and 0<fd<=100:
                expected=np.array([nr[q] if d[q]==fd-1 else 0 for q in board.table[p]],float)
                expected/=expected.sum();target=expected>0
                def predict(grid):
                    out=np.zeros((8,4),float)
                    assert fn(grid,board.width,board.height,p,prev,fd,rd,pf,pr,out)==1
                    return out
                complete=predict(board.tiles.encode())[:,0]
                assert np.array_equal(complete>0,target)
                err=max(err,float(np.max(np.abs(complete-expected))))
                observed=predict(bytes(trip.memory))
                assert np.all(observed[target,0]>0)
                if row["family"] in ("corridors","branching"):
                    assert np.all(observed[target,2:]>0)
                support=observed[:,0]>0
                counts["states"]+=1;counts["exact_support"]+=np.array_equal(support,target)
                counts["singleton"]+=int(sum(support)==1)
                counts["parent_keeps_or_increases"]+=int(not target[a])
                counts["proof_excludes_parent"]+=int(not support[a])
            prev=p;pf,pr=fd,rd;trip.step(a)
        counts["maps"]+=1
    assert err<1e-10,err
    put(SURVEY/"fuel-walk-audit.json",encode(dict(counts=counts,maximum_full_map_probability_error=err,
        native=digest(dll),source=digest(SURVEY/"fuel_walks.cpp"),independent=digest(HERE/"verify-wave4/review.py"))))
    print(counts,err,flush=True)


if __name__=="__main__":main()
