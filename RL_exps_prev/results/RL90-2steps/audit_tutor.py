"""Verify the four pilot trajectories per geometry in the independent simulator."""
from collections import Counter
import json
import sys
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(HERE/"verify-wave4"))
from review import Board,Trip


def main():
    source=SURVEY/"tutor-demonstrations"
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    counts={};actions=0;upper=0;maps_with_different=0
    for i in range(400):
        row=json.loads(raw[i])
        d=json.loads((source/f"{i:05}.json").read_bytes())
        assert row["geometry"]==d["geometry"]
        board=Board(row);base=d["runs"]["first"]["outcome"]=="SUCCESS"
        wins=[];routes=set()
        with np.load(source/f"{i:05}.npz") as samples:
            assert str(samples["geometry"])==row["geometry"]
            for mode,run in d["runs"].items():
                trip=Trip(board)
                route=bytes.fromhex(run["actions"])
                routes.add(route)
                for a in route:
                    assert trip.status=="RUNNING"
                    trip.step(a)
                assert trip.status==run["outcome"]
                actions+=len(route)
                success=trip.status=="SUCCESS"
                wins.append(success)
                y=samples[mode+"_action"];own=samples[mode+"_own"];mask=samples[mode+"_mask"]
                if len(y):
                    assert mask[np.arange(len(y)),y].all() and mask[np.arange(len(y)),own].all()
                counter=counts.setdefault(mode,Counter())
                counter.update(dict(wins=int(success),rescued=int(success and not base),lost=int(base and not success),
                                    states=len(y),disagreements=int(np.count_nonzero(y!=own)),episodes=1))
        upper+=any(wins);maps_with_different+=len(routes)>1
    paths=sorted([*source.glob("*.npz"),*source.glob("*.json")])
    assert len(paths)==800
    archive=HERE/"tutor-training-trips.zip"
    if not archive.exists():
        tmp=archive.with_suffix(".building")
        with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=4) as z:
            for path in paths:z.write(path,path.name)
        tmp.replace(archive)
    with ZipFile(archive) as z:
        assert len(z.namelist())==len(paths) and all(z.read(p.name)==p.read_bytes() for p in paths)
    put(SURVEY/"tutor-physical-audit.json",encode(dict(counts=counts,maps=400,actions=actions,per_map_upper=upper,
        routes_differ=maps_with_different,archive=digest(archive),physics=digest(HERE/"verify-wave4/review.py"))))
    print(counts,upper,actions,flush=True)


if __name__=="__main__":main()
