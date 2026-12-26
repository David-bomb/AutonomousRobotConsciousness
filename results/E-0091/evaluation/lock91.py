"""Независимая раскладка целых карт E91 и сверка источников эпизодов."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
BANK=ROOT/"results/E-0020/train-t01/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
OLD=ROOT/"results/E-0079/runs"
SPLIT=OLD/"CP-LOCK/split.json"
TAPES=[OLD/"CP-P/episodes.jsonl",OLD/"CP-T/episodes.jsonl"]
PINS={BANK:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      SPLIT:"a05d17bd8a7adbe071b23633a9b4b72552a71873a95d7f09b3f102038362bea9",
      TAPES[0]:"466a7b4c59e0554c33108e4804cf49c964734b38e535a2db4f9deaba4635ae4b",
      TAPES[1]:"bb988a780c4ec976ce3802e07e8512c92bd528096fd0dacc6866e925d80c2aff"}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):
    return json.loads(p.read_bytes())
def rows(p):
    if p in PINS and sha(p)!=PINS[p]:
        raise ValueError(f"source mismatch {p.name}")
    return [json.loads(s) for s in p.read_bytes().splitlines()]
def write(p,data):
    with p.open("x",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
def split(bank):
    pool=get(SPLIT)["rl"]
    assert sha(SPLIT)==PINS[SPLIT] and len(pool)==len(set(pool))==800
    families=defaultdict(list)
    for n in pool:
        families[bank[n]["family"]].append(n)
    roles={"fit":[],"diagnostic":[]}
    for _,names in sorted(families.items()):
        assert len(names)==80
        ordered=sorted(names,key=lambda n:hashlib.sha256(("91001/"+n).encode()).digest())
        roles["fit"].extend(ordered[:64]);roles["diagnostic"].extend(ordered[64:])
    return roles
def geom(rows):
    a=np.asarray([[c!="#" for c in r] for r in rows],bool)
    y,x=np.nonzero(a)
    a=a[y.min():y.max()+1,x.min():x.max()+1]
    return min((v.shape,np.packbits(v).tobytes()) for k in range(4)
               for q in [np.rot90(a,k)] for v in (q,np.fliplr(q)))
def main():
    bank={r["name"]:r for r in rows(BANK)}
    roles=split(bank)
    maps={n:k for k,ns in roles.items() for n in ns}
    assert len(maps)==800
    dev=rows(DEV)
    groups={k:{geom(bank[n]["grid"]) for n in ns} for k,ns in roles.items()}
    groups["dev"]={geom(r["grid"]) for r in dev}
    lengths={k:len(v) for k,v in groups.items()}
    matches={a+"/"+b:len(groups[a]&groups[b]) for a in groups for b in groups if a<b}
    data=[r for p in TAPES for r in rows(p)]
    slots=defaultdict(dict);seen=set();actual=defaultdict(set);moves=Counter();tapes=Counter()
    for r in data:
        u,i,arm,worker=r["id"].split("-")
        slot=(int(u),int(i));key=(arm,int(worker))
        name=r["name"];role=maps[name]
        assert bank[name]["family"]==r["family"] and key not in slots[slot] and r["id"] not in seen
        assert int(worker)==r["member"] and len(r["moves"])==r["steps"]
        assert bool(r["success"])==(r["status"]=="SUCCESS") and r["status"]!="RUNNING"
        seen.add(r["id"]);slots[slot][key]=name
        actual[role].add(name);moves[role]+=r["steps"];tapes[(name,r["moves"])]+=1
    assert len(data)==6144 and set(slots)=={(u,i) for u in range(1,193) for i in range(8)}
    for group in slots.values():
        assert len(set(group.values()))==1 and set(group)=={(a,w) for a in ("joint","own") for w in (0,1)}
    report=dict(pins={p.relative_to(ROOT).as_posix():v for p,v in PINS.items()},
                split=roles,unique_geometry=lengths,geometry_intersections=matches,slots=len(slots),
                episodes=len(data),represented={k:len(ns) for k,ns in actual.items()},transition_counts=dict(moves),
                unique_name_tapes=len(tapes),duplicate_tape_rows=len(data)-len(tapes))
    write(HERE/"RV91-L.json",report)
    print({k:v for k,v in report.items() if k not in ("pins","split")})
if __name__=="__main__":
    main()

