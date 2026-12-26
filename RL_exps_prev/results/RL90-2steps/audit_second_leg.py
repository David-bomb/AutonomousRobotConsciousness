"""Independently replay post-repair corrections from A, including unchanged paired routes."""
import argparse
from collections import Counter
import json
import sys
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(HERE/"verify-wave4"))
from review import Board,Trip


def replay(board,arm,baseline,counts):
    route=bytes.fromhex(arm["early"])
    steps={i:(a,b) for i,a,b in arm["changes"]}
    trip=Trip(board)
    for i,move in enumerate(route):
        assert trip.status=="RUNNING"
        if i in steps:
            old,new=steps[i]
            assert trip.services["R"]>0 and trip.services["F"]==0 and move==new and move!=old
        trip.step(move)
    assert trip.status==arm["handed_off"]
    counts.update(dict(prefix_actions=len(route),interventions=len(steps),changed_maps=int(bool(steps))))
    if baseline is None:return
    physical=bytes.fromhex(arm["run"]["actions"])
    assert physical.startswith(route) and arm["base"]==baseline["outcome"]
    if not steps:assert physical==bytes.fromhex(baseline["actions"])
    for a in physical[len(route):]:
        assert trip.status=="RUNNING"
        trip.step(a)
    assert trip.status==arm["run"]["outcome"] and trip.status!="RUNNING"
    before=baseline["outcome"]=="SUCCESS"
    after=trip.status=="SUCCESS"
    counts.update(dict(paired=1,base=int(before),end=int(after),gain=int(after and not before),
                       loss=int(before and not after),complete_actions=len(physical)))


def audit(n):
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    source=SURVEY/"second-leg-data";counts={k:Counter() for k in ("parent","pre-recovered")}
    files=[];labels=Counter()
    for i,line in enumerate(raw[:n]):
        route=source/f"{i:05}.json";states=route.with_suffix(".npz");files.extend((route,states))
        row=json.loads(line);board=Board(row)
        data=json.loads(route.read_bytes())
        base=prebase=None
        if i<600:
            base=json.loads((SURVEY/"late-opportunity-data"/route.name).read_bytes())["base"]
            prebase=json.loads((SURVEY/"recovery-rollin"/route.name).read_bytes())["run"]
        for mode,baseline in (("parent",base),("pre-recovered",prebase)):
            replay(board,data["arms"][mode],baseline,counts[mode])
        with np.load(states) as sample:
            assert str(sample["geometry"])==data["geometry"]==row["geometry"]
            own=sample["own"];y=sample["labels"]
            if len(own):
                mask=sample["mask"]
                assert mask[np.arange(len(own)),own].all()
                assert (y[:,:,1]<=y[:,:,0]).all()
                labels["maps"]+=1;labels["forks"]+=len(own)
                labels["unsafe_parent"]+=int((y[np.arange(len(own)),own,0]==0).sum())
                labels["mixed"]+=int((mask & (y[:,:,0]==0)).any(1).sum())
    archive=HERE/f"second-leg-demonstrations-{n}.zip"
    if not archive.is_file():
        tmp=archive.with_suffix(".building")
        with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=3) as z:
            for path in files:z.write(path,path.name)
        tmp.replace(archive)
    with ZipFile(archive) as z:
        assert len(z.namelist())==len(files) and all(z.read(p.name)==p.read_bytes() for p in files)
    record=dict(maps=n,arms=counts,training_labels=labels,archive=digest(archive),
                physics=digest(HERE/"verify-wave4/review.py"))
    put(SURVEY/f"second-leg-audit-{n}.json",encode(record))
    print(record,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("maps",type=int);audit(p.parse_args().maps)
