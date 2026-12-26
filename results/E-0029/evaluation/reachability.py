"""Проверка достижимости видов станций на 1000 заявленных T00-картах. Без симулятора."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label

root=Path(__file__).resolve().parents[2]
train=root/"E-0020/train-extra/train.jsonl"
assert hashlib.sha256(train.read_bytes()).hexdigest()=="def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"
maps={x["name"]:x for line in train.read_bytes().splitlines() if (x:=json.loads(line))}
paths=[root/"E-0020/vision/runs/J01t"/f"shard-{i:03}.json" for i in range(50)]
digest=hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in paths)).hexdigest()
assert digest=="fef6f091899a50a4fc49564afeaf6ce868e0c053d59d4bc41a0a9a0e5fc431a3"
names=[x["name"] for p in paths for x in json.loads(p.read_bytes())]
assert len(names)==len(set(names))==1000
problems=[]
absent={k:0 for k in "FR"}
for name in names:
    grid=np.array([list(row) for row in maps[name]["grid"]])
    components=label(grid!="#")[0]
    start,=components[grid=="A"]
    for k in "FR":
        stations=components[grid==k]
        if not len(stations):
            absent[k]+=1
        elif not (stations==start).any():
            problems.append(dict(name=name,kind=k))
result=dict(maps=len(names),whole_kind_unreachable=problems,whole_kind_absent=absent,shards_sha256=digest)
print(result)
(Path(__file__).with_name("reachability.json")).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

