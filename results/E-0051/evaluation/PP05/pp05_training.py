"""Independently verify the 384 paired PP03 controls and the E44 tensor freeze."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from check_archive import check
from repeat_plans import ROOT, sha, load_json, read_lines, save

EXP=ROOT/"results/E-0051"
run=EXP/"runs"
parts=load_json(run/"split.json")
print("split roots",list(parts)[:6])
banks={}
for tag,path,raw in (
    ("T00", ROOT/"results/E-0020/train-extra/train.jsonl", "def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
    ("T01", ROOT/"results/E-0020/train-t01/train.jsonl", "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3")):
    assert sha(path)==raw
    banks[tag]={r["name"]:r for r in read_lines(path)}
def reward(r):
    return r["success"]+.06*(int(r["refuels"]>0)+int(r["repairs"]>0))-.0005*min(r["steps"],400)
entries=read_lines(run/"PP03p-train.jsonl")+read_lines(run/"PP03-train.jsonl")
assert len(entries)==384
count=Counter(); names=set(); gains=Counter(); losses=Counter()
for index,r in enumerate(entries):
    batch,offset=divmod(index,16)
    tag = "T00" if offset<4 else "T01"
    bank_idx,j,n=(0,offset,4) if offset<4 else (1,offset-4,12)
    assert r["update"]==batch+1 and r["bank"]==tag
    assert r["name"]==parts[tag]["rl"][batch*n+j] and r["name"] not in names
    names.add(r["name"])
    assert int(np.random.SeedSequence([51003,batch+1,bank_idx,j]).generate_state(1)[0])==r["seed"]
    for row in (r,r["control"]):
        assert row["name"]==r["name"] and len(row["moves"])==row["steps"] and not check(banks[tag][r["name"]],row)
    assert abs(r["sampled_return"]-reward(r))<1e-10
    assert abs(r["baseline_return"]-reward(r["control"]))<1e-10
    assert abs(r["advantage"]-(r["sampled_return"]-r["baseline_return"]))<1e-10
    gains[tag]+=r["success"]>r["control"]["success"]
    losses[tag]+=r["success"]<r["control"]["success"]
    count[tag]+=1
torch.set_num_threads(1)
def frozen(path):
    d=torch.load(path,map_location="cpu",weights_only=True)
    return {k:v for k,v in d.items() if k.startswith("e44.")}
base=frozen(run/"before.pt")
assert base
for name in ("supervised.pt","frozen.pt"):
    d=frozen(run/name)
    assert d.keys()==base.keys() and all(torch.equal(v,d[k]) for k,v in base.items())
out=dict(pairs=len(entries),unique_maps=len(names),counts=count,gains=gains,losses=losses,
         e44_tensors_equal=len(base),sources={p.name:sha(p) for p in (run/"PP03p-train.jsonl",run/"PP03-train.jsonl",run/"split.json")})
save(EXP/"evaluation/PP05/training-audit.json",out)
print(out)
