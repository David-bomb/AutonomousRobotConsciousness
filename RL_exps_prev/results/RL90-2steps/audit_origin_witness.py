"""Check that the inverse generator retains the actual start and elapsed time on real prefixes."""
from collections import Counter
import ctypes as ct
import json

from audit_fuel_gradient import Board, Trip
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put


def main():
    lib=ct.CDLL(str(SURVEY/"origin_witness.dll"))
    test=lib.origin_test
    test.argtypes=[ct.c_char_p]*2+[ct.c_int]*8
    test.restype=ct.c_int
    source=ROOT/"results/E-0016/sequence/spatial/large.jsonl"
    rows=source.read_bytes().splitlines()
    counts=Counter()
    by_family={}
    restrictions=[]
    for i in range(600):
        row=json.loads(rows[i])
        b=Board(row)
        trip=Trip(b)
        original=json.loads((SURVEY/"late-opportunity-data"/f"{i:05}.json").read_bytes())["base"]
        records=by_family.setdefault(row["family"],Counter())
        for t,a in enumerate(bytes.fromhex(original["actions"])):
            if trip.services["F"]:break
            trip.snapshot()
            args=bytes(trip.memory),b.tiles.encode(),b.width,b.height,trip.p,b.goal,trip.f,trip.h
            truth=test(*args,b.start,t)
            assert truth>0,(row["name"],i,t,row["fuel"],row["health"],trip.f,trip.h)
            counts["frames"]+=1
            records["retained"]+=1
            if t%5==0:
                any_origin=test(*args,-1,-1)
                assert any_origin>=truth
                counts["expanded_checks"]+=1
                restrictions.append(any_origin)
            trip.step(a)
    restrictions.sort()
    report=dict(maps=600,counts=counts,by_family=by_family,compatible_origin_time_role_assignments={
        "min":restrictions[0],"median":restrictions[len(restrictions)//2],"max":restrictions[-1]},
        source=digest(source),plan=digest(HERE/"origin-witness-plan.json"),
        implementation=digest(SURVEY/"origin_witness.cpp"),simulator=digest(HERE/"verify-wave4/review.py"))
    put(SURVEY/"origin-witness-audit.json",encode(report))
    print(report,flush=True)


if __name__=="__main__":main()
