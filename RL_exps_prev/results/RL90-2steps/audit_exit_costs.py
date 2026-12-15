"""Check optimistic/known exit bounds and assess fixed traversal costs on training routes."""
import ctypes as ct
import json
from statistics import median

from prepare_wave3 import HERE, ROOT, SURVEY, digest, encode, put
from audit_fuel_gradient import Board, Trip, goal_dist


def main():
    path=SURVEY/"exit_costs.dll";fn=ct.CDLL(str(path)).exit_costs
    fn.argtypes=[ct.c_char_p]+[ct.c_int]*4+[ct.POINTER(ct.c_double)]
    fn.restype=ct.c_int
    source=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    errors=[[] for _ in range(7)]
    observations=0
    for i in range(0,600,7):
        row=json.loads(source[i]);b=Board(row);goal=goal_dist(b);trip=Trip(b)
        ref=json.loads((SURVEY/"late-opportunity-data"/f"{i:05}.json").read_bytes())
        steps=bytes.fromhex(ref["base"]["actions"])
        indices={0,1,4,10,len(steps)//2}
        if ref["first_irreversible"] is not None:indices.add(ref["first_irreversible"])
        for t,a in enumerate(steps[:max(indices)+1]):
            trip.snapshot()
            if t in indices:
                partial=(ct.c_double*56)();full=(ct.c_double*56)()
                for flat,out in ((bytes(trip.memory),partial),(b.tiles.encode(),full)):
                    assert fn(flat,b.width,b.height,trip.p,b.goal,out)==1
                for j,q in enumerate(b.table[trip.p]):
                    if q==trip.p:continue
                    truth=min(200,goal[q])
                    assert all(abs(full[j*7+k]-truth)<1e-7 for k in range(7))
                    assert partial[j*7]<=truth<=partial[j*7+1]
                    for k in range(7):
                        assert partial[j*7+k]+1e-8>=partial[j*7]
                        errors[k].append(abs(partial[j*7+k]-truth))
                observations+=1
            trip.step(a)
    result=dict(training_geometries=len(range(0,600,7)),observations=observations,
                legal_actions=len(errors[0]),median_absolute_errors=list(map(median,errors)),
                mean_absolute_errors=[sum(x)/len(x) for x in errors],
                native=digest(path),source=digest(SURVEY/"exit_costs.cpp"),independent=digest(HERE/"verify-wave4/review.py"))
    put(SURVEY/"exit-cost-audit.json",encode(result))
    print(result,flush=True)


if __name__=="__main__":
    main()
