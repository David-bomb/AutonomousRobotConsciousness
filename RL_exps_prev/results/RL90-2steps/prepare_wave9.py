"""Bind both worker seals and their prospective combination before a fresh comparison."""
import argparse
import json
import os
from prepare_wave3 import HERE, ROOT, DIP, digest, encode, put

FINGERPRINTS={"first-choice":"e9fa83cd4cb8099c4ec5bcfe15f69818f9b9ef8bd4a806599a73727c6bfec337",
              "topology/primary":"e4ca1a72ef56b2c395f9c3848d4faba12b81591cb33125b122c058eab33d1080"}


def material():
    hashes={}
    for name,expected in FINGERPRINTS.items():
        folder=DIP/"transfer"/name
        seal=folder/"seal.json"
        if digest(seal)!=expected:
            raise ValueError(f"Wrong registered seal: {seal}")
        files=json.loads(seal.read_bytes())["files"]
        for key,value in {**files,"seal.json":expected}.items():
            p=(folder/key).resolve()
            if not p.is_relative_to(ROOT) or digest(p)!=value:
                raise ValueError(f"Wrong registered dependency: {p}")
            hashes[p.relative_to(ROOT).as_posix()]=value
    return dict(plan=digest(HERE/"wave9-plan.json"),code=digest(HERE/"first_combined.py"),
                banks=digest(HERE/"development-seven/manifest.json"),dependency_hashes=hashes)


def verify():
    if json.loads((HERE/"wave9-candidates.json").read_bytes())!=material():
        raise ValueError("W9 candidate registration does not match its plan, bank manifest, or policy")


def decide():
    from evaluate_topology import compare
    verify()
    totals={family:compare(family,save=False) for family in ("first","combined")}
    eligible=[name for name,r in totals.items() if r["promoted"]]
    def rank(name):
        row=totals[name]["scores"]
        fresh=[row[str(i)]["candidate"] for i in range(1,5)]
        return min(fresh),sum(fresh),row["dev"],name=="first"
    winner=max(eligible,key=rank,default=None)
    report=dict(candidates=totals,promoted=winner,registration=digest(HERE/"wave9-candidates.json"))
    for family,result in totals.items():
        put(HERE/"first-central"/family/"decision.json",encode(result))
    put(HERE/"wave9-decision.json",encode(report))
    if winner is None:
        print("Neither worker composition qualified.")
        return
    folder=HERE/"wave9"
    folder.mkdir(exist_ok=True)
    put(folder/"first_combined.py",(HERE/"first_combined.py").read_bytes())
    put(folder/"selection.json",encode(dict(family=winner,decision=digest(HERE/"wave9-decision.json"))))
    files={os.path.relpath(ROOT/n,DIP/"wave9").replace("\\","/"):h for n,h in material()["dependency_hashes"].items()}
    for name in ("selection.json","first_combined.py"):files[name]=digest(folder/name)
    extra=dict(json.loads((DIP/"wave4/seal.json").read_bytes())["extra_train"])
    for n,r in json.loads((HERE/"development-seven/manifest.json").read_bytes())["banks"].items():
        extra["../development-seven/"+n]=r["sha256"]
    put(folder/"seal.json",encode(dict(entry="first_combined",weights="selection.json",pythonpath=["."],
                                       files=files,extra_train=extra)))
    print(winner,digest(folder/"seal.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("freeze","decide"))
    if p.parse_args().action=="freeze":
        put(HERE/"wave9-candidates.json",encode(material()))
        print(digest(HERE/"wave9-candidates.json"))
    else:decide()
