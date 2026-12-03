"""Verify the independent training hold bank against documented active-component fitting banks."""
from collections import Counter
from hashlib import sha256
from itertools import islice
import json

from first_policy import DIP,HERE,RUN


def read_rows(path,start=0,stop=None):
    with path.open("rb") as f:
        return [json.loads(line) for line in islice(f,start,stop)]


def choose_hold(pool):
    from trials import save
    assert (HERE/"freeze.json").is_file(),"Отложенные карты открываются после фиксации"
    provisional=pool[:100]
    save(HERE/"hold-initial-bank.json",dict(ranges=[["sequence/train.jsonl",1400,1500]],
         maps=[dict(id=r["name"],geometry=r["geometry"],tier=r["tier"]) for r in provisional]))
    source=DIP/"results/E-0016"
    byname={r["name"]:r["geometry"] for r in read_rows(source/"sequence/train.jsonl")}
    raw=(HERE/"path-head-training-names.json").read_bytes()
    assert sha256(raw).hexdigest()=="334295c704bc226889b68dabd0b07f46fd0a40a6fc0af0837407fd26c8585254"
    head={byname[name] for name in json.loads(raw)}
    assert len(head)==716
    sources={"path-head.pt / 716 unique training-map names":head}
    data=read_rows(source/"data/train.jsonl")
    large=read_rows(source/"sequence/spatial/large.jsonl",0,8400)
    sources["paths.bin / dictionary"]=set(r["geometry"] for r in data[200:800])
    sources["spatial.pt / supervised and validation"]=set(r["geometry"] for r in large)
    sources["fuelreturn/weights.json / train and train-pick superset"]=set(r["geometry"] for r in data)
    for file in ("train-phase.jsonl","train-reserve.jsonl"):
        sources["departure/"+file]=set(r["geometry"] for r in read_rows(RUN/"departure"/file))
    add_more(sources,source,byname,data)
    exclusion=set.union(*sources.values())
    count=Counter()
    retained=[]
    for row in pool:
        if row["geometry"] not in exclusion and count[row["tier"]]<25:
            retained.append(row)
            count[row["tier"]]+=1
    assert len(retained)==100 and set(count.values())=={25}
    initial={r["geometry"] for r in provisional}
    actual={r["geometry"] for r in retained}
    assert len(initial&head)==41 and not actual&exclusion
    audit={k:dict(geometries=len(v),initial_intersection=len(initial&v),final_intersection=len(actual&v),
                  sorted_hash=sha256("\n".join(sorted(v)).encode()).hexdigest()) for k,v in sources.items()}
    save(HERE/"hold-ancestry.json",dict(sources=audit,initial_retained=len(initial&actual),
              initial_sha256=sha256("\n".join(sorted(initial)).encode()).hexdigest(),
              final_sha256=sha256("\n".join(sorted(actual)).encode()).hexdigest()))
    return retained


def add_more(sources,source,byname,data):
    previous=source/"prev-two"
    names=json.loads((previous/"registration.json").read_bytes())["groups"]
    for group in ("clean","deviate","terminal","probe"):
        sources["wave1.pt / registered "+group]={byname[n] for n in names[group]}
    cautious=set()
    for seed in range(9176420,9176428):
        cautious.update(row["geometry"] for row in json.loads((previous/"conservative"/f"{seed}.json").read_bytes()))
    sources["wave3-conservative / cautious fit and selection superset"]=cautious
    origins=byname|{r["name"]:r["geometry"] for r in data}
    for label in ("train-600","partial-100"):
        manifest=json.loads((source/"sequence"/f"prepare-{label}.json").read_bytes())
        sources["mission600/rl.pt / "+label]={origins[n] for n in manifest["names"]}
    for split in ("fit-used","pick"):
        manifest=json.loads((HERE/(split+"-bank.json")).read_bytes())
        sources["first-head / "+split]={r["geometry"] for r in manifest["maps"]}
