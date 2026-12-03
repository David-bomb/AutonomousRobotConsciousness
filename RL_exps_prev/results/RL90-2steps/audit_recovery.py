"""Replay the altered early paths and complete the physical check on the 600 paired maps."""
import argparse
from collections import Counter
import json
import sys
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(HERE/"verify-wave4"))
from review import Board,Trip


def main(num):
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    source=SURVEY/"recovery-rollin";counts=Counter();parts=Counter();files=[]
    for i in range(num):
        jpath=source/f"{i:05}.json";npath=source/f"{i:05}.npz";files.extend((jpath,npath))
        row=json.loads(raw[i]);record=json.loads(jpath.read_bytes())
        with np.load(npath) as data:
            assert row["geometry"]==record["geometry"]==str(data["geometry"])
            assert len(data["edited"])==len(data["image"])
            if len(data["image"]):
                own=data["prior"].argmax(1)
                assert np.all(data["edited"]==~data["safe"][np.arange(len(own)),own])
                counts["saved_forks"]+=len(own)
                counts["mixed_viability"]+=int((data["mask"]&~data["safe"]).any(1).sum())
                counts["recorded_changes"]+=int(data["edited"].sum())
        moves=bytes.fromhex(record["early"])
        trip=Trip(Board(row))
        for a in moves:
            assert trip.status=="RUNNING"
            trip.step(a)
        assert trip.n==record["early_steps"] and trip.status==record["stage"]
        assert trip.services["F"]==record["first_refuel"] and trip.services["R"]==record["first_repair"]
        for t,own,a in record["changes"]:assert moves[t]==a and a!=own
        counts["interventions"]+=len(record["changes"])
        counts["maps_with_intervention"]+=bool(record["changes"])
        counts["all_prefix_actions"]+=trip.n
        if i<600:
            base=json.loads((SURVEY/"late-opportunity-data"/jpath.name).read_bytes())["base"]
            assert base["outcome"]==record["base"]
            rest=bytes.fromhex(record["run"]["actions"]);assert rest.startswith(moves)
            if not record["changes"]:assert rest==bytes.fromhex(base["actions"])
            for a in rest[len(moves):]:
                assert trip.status=="RUNNING"
                trip.step(a)
            assert trip.status==record["run"]["outcome"]
            a,b=record["base"]=="SUCCESS",trip.status=="SUCCESS"
            parts.update(dict(paired=1,base=int(a),teacher=int(b),rescued=int(b and not a),
                              lost=int(a and not b),complete_actions=trip.n))
    archive=HERE/f"recovery-demonstrations-{num}.zip"
    if not archive.exists():
        tmp=archive.with_suffix(".building")
        with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=4) as z:
            for p in files:z.write(p,p.name)
        tmp.replace(archive)
    with ZipFile(archive) as z:
        assert len(z.namelist())==len(files) and all(z.read(p.name)==p.read_bytes() for p in files)
    put(SURVEY/f"recovery-audit-{num}.json",encode(dict(maps=num,counts=counts,paired=parts,
        archive=digest(archive),physics=digest(HERE/"verify-wave4/review.py"))))
    print(num,parts,counts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("maps",type=int);main(p.parse_args().maps)
