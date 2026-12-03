"""Проверка сырых диагностических меток независимым BFS по T00. Среда не создаётся."""
from collections import Counter,deque
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
r=here.parent/"runs"
root=here.parents[1]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]
train=root/"E-0020/train-extra/train.jsonl"
assert sha(train)=="def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"
maps={x["name"]:x for x in rows(train)}
index=rows(r/"O01d-index.jsonl")
offsets=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))

@lru_cache(maxsize=3)
def distances(name,sites):
    grid=maps[name]["grid"]
    w,h=len(grid[0]),len(grid)
    neighbors=np.full((w*h,8),-1,dtype=int)
    for y,row in enumerate(grid):
        for x,c in enumerate(row):
            if c=="#":continue
            for a,(dx,dy) in enumerate(offsets):
                ox,oy=x+dx,y+dy
                if 0<=ox<w and 0<=oy<h and "#" not in (grid[oy][ox],grid[oy][x],grid[y][ox]):
                    neighbors[y*w+x,a]=oy*w+ox
    table=np.full((len(sites),w*h),10000,dtype=int)
    for i,site in enumerate(sites):
        queue=deque([site]);table[i,site]=0
        while queue:
            p=queue.popleft()
            for q in neighbors[p]:
                if q>=0 and table[i,q]==10000:
                    table[i,q]=table[i,p]+1
                    queue.append(q)
    return table,neighbors

out=Counter()
has_mismatch=[]
names=set()
files=rows(r/"O01d-shards.jsonl")
for shard in range(9,50,10):
    file=r/f"o-labels-{shard:03}.npz"
    assert sha(file)==files[shard]["sha256"]
    with np.load(file,allow_pickle=False) as t:
        saved={k:t[k] for k in ("kind","near0","nearest","moves")}
    for step in (v for v in index if v["shard"]==shard and v["split"]=="diagnostic"):
        idx=step["row"];pos=step["position"];sites=tuple(step["sites"]);n=len(sites)
        names.add(step["name"])
        dist,neighbors=distances(step["name"],sites)
        d=dist[:,pos]; kinds=saved["kind"][idx,:n]
        truth=np.zeros(n,bool)
        dest=neighbors[pos]
        mask=dest>=0
        correct=(dist[:,np.maximum(0,dest)]==d[:,None]-1)&mask
        for kind in (1,2):
            subset=(kinds==kind)&(d<10000)
            if subset.any():
                nearest=subset&(d==d[subset].min()); truth|=nearest
                out["groups_with_station"]+=1
                out["tied_groups"]+=int(nearest.sum()>1)
                out["nearest_labels"]+=int(nearest.sum())
        kept=saved["near0"][idx,:n]>-999
        if not (np.array_equal(truth,saved["nearest"][idx,:n]) and np.array_equal(correct,saved["moves"][idx,:n]) and np.all(kept[truth])):
            has_mismatch.append([step["name"],step["step"]])
        out["snapshots"]+=1
        out["true_pairs"]+=int(correct.sum())
out["maps"]=len(names)
result=dict(counts=dict(out),mismatches=has_mismatch,method="Independent eight-neighbor BFS on recorded T00 positions; both diagonal corners free.")
print(result)
(here/"label-check.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

