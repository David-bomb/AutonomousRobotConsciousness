"""Ретроспективная проверка отбора по отложенным 40 картам внутри подготовки одной сети."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean,median
import json

from frontier_data import FOLDER
from protocol import HERE,course,digest,read

OUT=HERE/"selection39-check"
CUT="leader39-retention/generation1/fresh/models/warm/2048"


def main():
    src=read(FOLDER/"probe.json")
    ids={k:{x["name"] for x in src[k]} for k in ("native","d32","d16")}
    events={}
    with (HERE/"events.jsonl").open(encoding="utf-8") as f:
        for line in f:
            a=json.loads(line)
            if a["event"]!="elite-donor-measured":continue
            events[a["folder"]]=a
            if a["folder"]==CUT:break
        else: raise ValueError(CUT)
    spec=dict(code=digest(Path(__file__)),cut=CUT,probe=digest(FOLDER/"probe.json"),
              denominators={k:len(v) for k,v in ids.items()},sha=sha256(json.dumps(events,sort_keys=True).encode()).hexdigest(),
              design="For each preparation directory with two or more frozen steps compare earliest vs nominee "
                     "by native/d32/d16/earlier in that order. Recount actual tapes. Summarize winner, tie, loss "
                     "on dev separately on all and warm arms. Separately count consecutive strict gains on "
                     "native matched against dev sign; these comparisons are correlated within preparation. "
                     "Dev maximum is descriptive only. No weights selected or training triggered by this audit.")
    course.register(OUT/"registration.json",spec)
    arms=defaultdict(list)
    checks={}
    for folder,event in events.items():
        p=HERE/folder
        s=read(p/"summary.json")
        assert s["weights"]==event["weights"]==digest(p/"weights.pt")
        row=dict(folder=folder,step=s["step"],arm=s["config"]["arm"],weights=s["weights"])
        verified={}
        for band in ("dev","native","d32","d16"):
            root=p/band if band=="dev" else p/"frontier-probe"/band
            rs=read(root/"rides.json")
            plan=read(root/"plan.json")
            assert plan["greedy"] and plan["weights"]==s["weights"]
            names={z["name"] for z in rs}
            assert set(plan["ids"])==names and len(names)==len(rs)
            if band=="dev":assert len(names)==100
            else:assert names==ids[band]
            row[band]=sum(z["success"] for z in rs)
            assert row[band]==(s[band] if band=="dev" else s["probe"][band]["wins"])
            verified[band]=digest(root/"rides.json")
        assert row["dev"]==event["dev"] and row["native"]==event["held_native"]
        arms[p.parent.relative_to(HERE).as_posix()].append(row)
        checks[folder]=verified
    records={}
    def sign(a,b):return "up" if a>b else "down" if a<b else "tie"
    for label,seq in arms.items():
        seq.sort(key=lambda q:q["step"])
        assert len({q["step"] for q in seq})==len(seq) and len({q["arm"] for q in seq})==1
        if len(seq)<2:continue
        choice=max(seq,key=lambda q:(q["native"],q["d32"],q["d16"],-q["step"]))
        pairs=[sign(y["dev"],x["dev"]) for x,y in zip(seq,seq[1:]) if y["native"]>x["native"]]
        records[label]=dict(rows=seq,arm=choice["arm"],selected=choice["step"],early=seq[0]["step"],
                   max_dev=max(q["dev"] for q in seq),early_dev=seq[0]["dev"],selected_dev=choice["dev"],
                   held_improved=choice["native"]>seq[0]["native"],diff=choice["dev"]-seq[0]["dev"],pairs=pairs)
    totals={}
    for arm in ("all","warm","cold"):
        data=[v for v in records.values() if arm=="all" or v["arm"]==arm]
        if not data:continue
        totals[arm]=dict(branches=len(data),later=sum(x["early"]!=x["selected"] for x in data),
            vs_earliest=Counter(sign(x["diff"],0) for x in data),
            improved_native=Counter(sign(x["diff"],0) for x in data if x["held_improved"]),
            consecutive=Counter(a for x in data for a in x["pairs"]),
            equals_peak=sum(x["selected_dev"]==x["max_dev"] for x in data),
            mean_dev_change=mean(x["diff"] for x in data),median_dev_change=median(x["diff"] for x in data))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),points=len(events),
                  audits=checks,arms=records,counts=totals))
    print(len(events),totals,flush=True)


if __name__=="__main__":main()
