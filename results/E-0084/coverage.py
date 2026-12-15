"""Count completed development rides without importing any navigation controller."""
import argparse
from collections import Counter
from functools import reduce
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from operator import or_
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEV = ROOT / "E-0018/data/dev.jsonl"
SOURCES = HERE / "source-paths.json"
DEV_SHA = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
SOURCE_SHA = "012d926411457fca9dbad71f95ddc7bea2b7c262a1d9c4c5c0b37380a8a43688"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def data(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def table():
    if digest(SOURCES) != SOURCE_SHA or digest(DEV) != DEV_SHA:
        raise ValueError("unapproved list or development bank")
    paths = json.loads(SOURCES.read_bytes())
    bank = data(DEV)
    names = {r["name"]: r["family"] for r in bank}
    if len(bank) != len(names) or len(names) != 100 or set(Counter(names.values()).values()) != {10}:
        raise ValueError("invalid development manifest")
    masks, hashes = {}, {}
    for key, raw in paths.items():
        path = ROOT / raw
        rows = data(path)
        indexed = {r["name"]:r for r in rows}
        if indexed.keys() != names.keys() or len(rows) != len(names):
            raise ValueError((key, "map coverage"))
        mask = 0
        for i, (name, family) in enumerate(names.items()):
            r = indexed[name]
            good = r["status"] == "SUCCESS"
            if (r.get("family", family) != family or r["status"] not in {"SUCCESS","EMPTY","BROKEN","LIMIT"}
                    or r.get("success", good) != good or len(r["moves"]) != r["steps"]):
                raise ValueError((key, name, "inconsistent outcome"))
            mask |= int(good) << i
        masks[key], hashes[key] = mask, digest(path)
    return names, masks, hashes


def summarize(names, masks):
    keys, values = list(masks), list(masks.values())
    union = reduce(or_, values, 0)
    families = {}
    for family in sorted(set(names.values())):
        selected = sum(1 << i for i,f in enumerate(names.values()) if f == family)
        s = [(v & selected).bit_count() for v in values]
        families[family] = dict(any=(union & selected).bit_count(), best=max(s),
                                best_names=[k for k,n in zip(keys,s) if n==max(s)])
    per_map = {n:[k for k,v in masks.items() if v & (1<<i)] for i,n in enumerate(names)}
    return dict(policies={k:v.bit_count() for k,v in masks.items()}, any=union.bit_count(),
                best=max(v.bit_count() for v in values), family_bound=sum(f["best"] for f in families.values()),
                unique={k:sum(row==[k] for row in per_map.values()) for k in keys},
                multiplicity=Counter(map(len,per_map.values())),families=families,per_map=per_map)


def best_groups(masks):
    best = {}
    for k in range(1,6):
        highest, ties, first, n = -1, 0, None, 0
        for labels in combinations(masks,k):
            score=reduce(or_, (masks[label] for label in labels)).bit_count()
            n+=1
            if score>highest:
                highest,ties,first=score,1,labels
            elif score==highest:
                ties+=1
        assert n==comb(len(masks),k)
        best[k]=dict(score=highest,first=first,ties=ties,combinations=n)
    return best


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("COV-LOCK","COV-COUNT"))
    tag=parser.parse_args().tag
    out=HERE/"runs"/tag
    out.mkdir(parents=True,exist_ok=False)
    try:
        names,masks,hashes=table()
        if tag=="COV-LOCK":
            save(out/"pins.json",dict(files=hashes,registry=SOURCE_SHA,bank=DEV_SHA,code=digest(Path(__file__))))
        else:
            pins=json.loads((out.parent/"COV-LOCK/pins.json").read_bytes())
            if pins["files"]!=hashes or pins["code"]!=digest(Path(__file__)):
                raise ValueError("inputs changed after lock")
            keys=list(masks)
            report={group:summarize(names,{k:masks[k] for k in labels})
                    for group,labels in (("earlier",keys[:13]),("additional",keys[13:]),("combined",keys))}
            report["best_groups"]=best_groups(masks)
            save(out/"result.json",report)
    except Exception as error:
        save(out/"failure.json",dict(error=repr(error)))
        raise
