"""Повторно вывести истинные метки PH01 из сохранённых позиций, без симулятора."""
from collections import defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
RUN=HERE.parent/"runs"
E20=HERE.parents[1]/"E-0020"
MOVES=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))


def rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def check_one(grid,examples):
    h,w=len(grid),len(grid[0])
    adj={}
    sites=[[],[]]
    for y,row in enumerate(grid):
        for x,ch in enumerate(row):
            if ch=="#":
                continue
            if ch in "FR":
                sites["FR".index(ch)].append((x,y))
            neighbors=[]
            for dx,dy in MOVES:
                X,Y=x+dx,y+dy
                valid=0<=X<w and 0<=Y<h and "#" not in (grid[Y][X],grid[y][X],grid[Y][x])
                neighbors.append((X,Y) if valid else None)
            adj[x,y]=neighbors
    fields=[]
    for group in sites:
        queue=deque(group)
        ds=dict.fromkeys(group,0)
        while queue:
            p=queue.popleft()
            for q in adj[p]:
                if q is not None and q not in ds:
                    ds[q]=ds[p]+1
                    queue.append(q)
        fields.append(ds)
    for ex in examples:
        pos=tuple(ex["position"])
        readings=[ds.get(pos) for ds in fields]
        assert readings==ex["readings"]
        yield [[bool(d and ds.get(q)==d-1) for q in adj[pos]] for d,ds in zip(readings,fields)]


def main():
    split=json.loads((RUN/"split.json").read_bytes())
    split_hash=json.loads((RUN/"split-sha.json").read_bytes())["sha256"]
    assert sha256((RUN/"split.json").read_bytes()).hexdigest()==split_hash
    index=defaultdict(list)
    for rec in rows(RUN/"PH01-index.jsonl"):
        index[rec["bank"],rec["group"],rec["name"]].append(rec)
    all_names=set()
    stats={}
    for bank,rel,seed,h in (("T00","train-extra/train.jsonl",40000,"def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
                            ("T01","train-t01/train.jsonl",40001,"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3")):
        raw=(E20/rel).read_bytes()
        assert sha256(raw).hexdigest()==h
        maps={row["name"]:row["grid"] for row in map(json.loads,raw.splitlines())}
        names=list(maps)
        order=[names[j] for j in np.random.default_rng(seed).permutation(len(names))[:1024]]
        for group,selected in (("pilot",order[:32]),("fit",order[32:432]),("diagnostic",order[432:512]),("rl",order[512:])):
            assert selected==split[bank][group] and set(selected).isdisjoint(all_names)
            all_names.update(selected)
            if group not in ("fit","diagnostic"):
                continue
            check=[]
            for name in selected:
                examples=index[bank,group,name]
                assert 1<=len(examples)<=12
                check.extend(check_one(maps[name], examples))
            with np.load(RUN/f"PH01-{bank}-{group}.npz",allow_pickle=False) as shard:
                labels=shard["labels"]
                assert np.array_equal(np.array(check,bool),labels)
                stats[bank+"-"+group]=dict(maps=len(selected),observations=len(check),
                         resource_action_labels=int(labels.size),nonempty_resource_targets=int(labels.any(-1).sum()))
    assert len(all_names)==2048
    result=dict(split_sha256=split_hash,distinct_map_names=len(all_names),partitions=stats,mismatched_resource_action_labels=0)
    with (HERE/"teacher-audit.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result)


if __name__=="__main__":
    main()
