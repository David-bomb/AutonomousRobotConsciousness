"""Recompute the E56 split, diagnostic denominators and map-balanced effects from original rows."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "runs"
T01 = HERE.parents[1] / "E-0020/train-t01/train.jsonl"


def read(name):
    return json.loads((RUN / name).read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def audit():
    split = read("split.json")
    receipt = read("split-sha.json")
    assert sha(T01) == receipt["sources"]["T01"] == "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    assert sha(RUN / "split.json") == receipt["sha256"]
    names = [row["name"] for row in rows(T01)]
    assert len(set(names)) == len(names) == 8000
    expected = [names[i] for i in np.random.default_rng(56000).permutation(len(names))[:2544]]
    assert [len(split[k]) for k in ("fit", "diagnostic", "rl")] == [2000,160,384]
    assert expected == split["fit"] + split["diagnostic"] + split["rl"]
    shards = rows(RUN / "DS01-shards.jsonl")
    assert len(shards) == 54 and all(s["sha256"] == sha(RUN/s["file"]) for s in shards)
    trips = rows(RUN / "DS01-trips.jsonl")
    for group in ("fit","diagnostic"):
        assert [r["name"] for r in trips if r["group"]==group] == split[group]
    intended = {(r["name"],t) for r in trips if r["group"]=="diagnostic" for t in r["snapshots"]}
    observations = rows(RUN / "DS02d-observations.jsonl")
    assert {(r["name"],r["step"]) for r in observations} == intended and len(intended)==len(observations)
    proof = Counter()
    sat = Counter()
    metrics = defaultdict(lambda:defaultdict(list))
    for r in observations:
        sat[r["status"]] += 1
        assert r["status"] in (1,2) and (r["status"]==1) == (r["joint"]>0)
        for q in r["forced"]:
            proof[f'{q["answer"]}_true{int(q["true_first"])}']+=1
        for mode, prediction in r["modes"].items():
            action = prediction["move"][0]
            true_bits = r["truth"][0]
            if r["lengths"][0]>0:
                hit = action>=0 and bool(true_bits&(1<<action))
                assert hit==bool(prediction["hit"][0])
                metrics[mode+"_B_hit"][r["name"]].append(hit)
                metrics[mode+"_B_mass"][r["name"]].append(prediction["mass"][0])
    summary = read("DS02d-summary.json")
    assert {str(k):v for k,v in sat.items()}==summary["statuses"] and proof==summary["proofs"] and proof["0_true1"]==0
    stats={}
    for k,data in metrics.items():
        stat = dict(maps=len(data),n=sum(map(len,data.values())),mean=mean(map(mean,data.values())))
        ref = summary["sections"]["all"][k]
        assert (stat["maps"],stat["n"])==(ref["maps"],ref["n"]) and abs(stat["mean"]-ref["mean"])<1e-10
        stats[k]=stat
    no_raw = [r for r in observations if not r["raw_joint"]]
    recovered=sum(r["joint"]>0 for r in no_raw)
    changed=sum(r["changed_mass"] for r in observations)
    assert (len(no_raw),recovered,changed)==(summary["no_raw"],summary["recovered"],summary["changed_mass"])
    math = read("DS-M-result.json")
    synthetic={k:sum(r[k] for r in math["cases"]) for k in ("tasks","directions","excluded")}
    assert all(math[k] for k in ("isolated_joint_conflict","forbidden_diagonal_rejected","unknown_cap","nonidentifiable_B"))
    return dict(split_sha256=receipt["sha256"],shards=len(shards),trips=len(trips),synthetic=synthetic,
                diagnostic_maps=len(split["diagnostic"]),snapshots=len(observations),statuses=dict(sat),forced=dict(proof),
                no_raw=len(no_raw),recovered=recovered,changed_mass=changed,metrics=stats,
                source_sha256={k:sha(RUN/k) for k in ("DS-M-result.json","DS00-dev.jsonl","DS01-shards.jsonl","DS02d-observations.jsonl","DS02d-summary.json")})


if __name__=="__main__":
    result=audit()
    with (HERE/"diagnostic-audit.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
        file.write("\n")
    print(json.dumps(result))
