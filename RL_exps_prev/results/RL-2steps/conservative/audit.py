"""Replay training journeys and verify cold component hashes without loading any controls."""
from hashlib import sha256
import json
from pathlib import Path
from importlib import import_module
import numpy as np

training = import_module("results.RL-2steps.conservative.train")
OUT=training.OUT
Move=training.MOVES


def loadj(path):
    return json.loads(path.read_bytes())


def collect(groups):
    manifest={}
    for folder, rows, partial in groups:
        cases={}
        steps=0
        samples=0
        for row in rows:
            path=folder/(row["name"]+".npz")
            with np.load(path) as d:
                assert str(d["geometry"])==row["geometry"]
                actions=d["actions"].tolist()
                count=len(d["x"]) if "x" in d else 0
                env=training.Environment(training.data.level(row),health_period=2)
                for a in actions:
                    env.step(Move[a])
                    assert env.moved
                if partial:
                    assert str(d["outcome"])==env.status.name
                    assert env.status!=training.Status.RUNNING or training.cautious.complete(env.view.memory)
                else:
                    assert env.status==training.Status.SUCCESS
                steps+=len(actions);samples+=count
                cases[row["name"]]=training.digest(path)
        manifest[folder.name]=dict(files=len(rows),hashes_sha256=sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest(),
                                   physical_steps=steps,samples=samples)
    return manifest


def main():
    mission, clean, deviate=training.chosen_rows()
    maps=training.archived("prev-two.cautious_bank").bank("fit")
    groups=[(OUT/"features"/kind, rows, False) for kind,rows in (("mission",mission),("clean",clean),("deviate",deviate))]
    groups.append((OUT/"prefix",maps,True))
    result=collect(groups)
    m=loadj(OUT/"mission.json");s=loadj(OUT/"supervised.json");t=loadj(OUT/"terminal.json");c=loadj(OUT/"correction.json")
    assert m["sha256"]==training.digest(OUT/"mission.pt")
    assert s["mission"]==m["sha256"] and s["weight"]==training.digest(OUT/"supervised.pt")
    assert t["parent"]==s["weight"] and t["weight"]==training.digest(OUT/"early.pt")
    assert c["early"]==t["weight"] and c["weights"]==training.digest(OUT/"correction.pt")
    assert m["samples"]==result["mission"]["samples"]
    assert s["samples"]==result["clean"]["samples"]+result["deviate"]["samples"]
    assert c["samples"]==result["prefix"]["samples"]
    training.save_json(OUT/"audit.json",dict(period=2,groups=result,source_sha256={
        p.name:training.digest(p) for p in (OUT/"train.py",Path(__file__),OUT.parent/"shared/teacher.py")} ))
    print("replayed",sum(d["files"] for d in result.values()),"journeys;",
          sum(d["physical_steps"] for d in result.values()),"real steps")


if __name__=="__main__":
    main()