"""Reopen the registered controller and its parents, then reproduce named complete action traces."""
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
import json
import sys
import zipfile
import numpy as np
from banks import HERE,DIP,FUEL,rows,put,sha
import arrival_policy as policy
from collect import level
from maze.environment import Environment,Status
from rl90_wave4 import load as load_wave4


def main():
    registration=json.loads((HERE/"seal.json").read_bytes())
    installed=DIP/"results/RL90-2steps/margins/arrival-margin"
    for name,digest in (registration["files"]|registration["extra_train"]).items():
        assert sha((installed/name).resolve())==digest,name
    winner=json.loads((HERE/"freeze.json").read_bytes())["winner"]
    parent4=DIP/"results/RL90-2steps/wave4"
    w4=(parent4/json.loads((parent4/"seal.json").read_bytes())["weights"]).read_bytes()
    wstrict=(FUEL/"frozen.pt").read_bytes()
    wmargin=(installed/"frozen.pt").read_bytes()
    spec=spec_from_file_location("frozen_arrival_external",installed/"arrival_policy.py")
    published=module_from_spec(spec);spec.loader.exec_module(published)
    samples=[]
    with zipfile.ZipFile(HERE/"physical-episodes.zip") as archive:
        for split in ("hold-1","hold-2"):
            bank=rows(split)
            for offset in (0,25,50,75):
                row=bank[offset];records=json.loads(archive.read(split+"/"+row["name"]+".json"))["arms"]
                for name,ctrl in (("wave4",load_wave4(w4)),("fuel-strict",policy.previous.load(wstrict)),(winner,published.load(wmargin))):
                    e=Environment(level(row),health_period=2);expected=records[name];actual=bytes.fromhex(expected["actions"])
                    pair=(None,None);digest=sha256();matched=0
                    for n,a in enumerate(actual):
                        v=e.view;assert e.status is Status.RUNNING
                        z=np.asarray(ctrl.scores(v),dtype=np.float64)
                        if name=="wave4":assert np.array_equal(z,policy.previous.baseline(v,pair))
                        if name=="fuel-strict":assert np.array_equal(z,policy.reference(v,pair))
                        assert int(z.argmax())==a
                        digest.update(z.astype("<f8").tobytes())
                        pair=(v.fuel_distance,v.repair_distance);e.step(policy.MOVES[a]);matched+=1
                    assert e.status.name==expected["outcome"]
                    samples.append(dict(split=split,id=row["name"],arm=name,steps=matched,outcome=e.status.name,
                               all_eight_scores_sha256=digest.hexdigest()))
    put(HERE/"package-check.json",dict(seal=sha(installed/"seal.json"),registered=len(registration["files"]),
        source_banks=len(registration["extra_train"]),episodes=len(samples),total_steps=sum(r["steps"] for r in samples),samples=samples))
    print("package independently replayed",len(samples),sum(r["steps"] for r in samples))


if __name__=="__main__":main()
