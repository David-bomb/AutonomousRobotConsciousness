"""Generate independent post-selection banks and replay the registered agent against wave9."""
import argparse
from collections import Counter
import importlib
import json
import os
import sys
from compare_probe import trial
from prepare_wave3 import HERE,ROOT,DIP,digest,encode,put
from selected_policy_entry import MODULES

PLAN=HERE/"transfer-policy-plan.json"
POLICIES=json.loads(PLAN.read_bytes())


def prepare(family):
    info=POLICIES["families"][family];wave=info["wave"]
    report=HERE/"terminal-confirmation"/family
    decision=json.loads((report/"decision.json").read_bytes())
    assert decision["qualified"]
    selection=json.loads((report/"selection.json").read_bytes())
    assert decision["selection"]==digest(report/"selection.json")
    for n,h in selection["hashes"].items():assert digest(HERE/n)==h
    prior=DIP/"wave9/seal.json"
    assert digest(prior)==POLICIES["baseline"]
    for n,h in json.loads(prior.read_bytes())["files"].items():assert digest((prior.parent/n).resolve())==h
    folder=HERE/f"transfer-banks-{wave}";folder.mkdir(exist_ok=True)
    # Include historical controls by fingerprint only. Also check later dated, disjoint local banks.
    resource=HERE.parent/"diplom-rl90-resource"
    if not resource.is_dir():resource=HERE/"resource"
    source=resource/"excluded-before-budget.txt"
    forbidden=set(source.read_text(encoding="ascii").splitlines())
    from bank_exclusions import extra
    additional,comparison=extra()
    forbidden.update(additional)
    for bank in [*HERE.glob("*-hold"),*HERE.glob("transfer-banks-*"),resource/"budget-returns"]:
        if bank==folder:continue
        names=list(bank.glob("block-*.jsonl"))+list(bank.glob("hold-*.jsonl"))
        for path in names:
            for line in path.read_bytes().splitlines():
                row=json.loads(line)
                if "grid" in row:forbidden.add(row["geometry"])
    sys.path.insert(0,str(ROOT))
    gen=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps")
    banks={}
    for i,seed in enumerate(info["seeds"],1):
        path=folder/f"block-{i}.jsonl"
        if not path.is_file():
            gen.SEED=seed;rows=[]
            for row in gen.generate(excluded=forbidden):
                rows.append(dict(row,name=f'fresh-{seed}-{row["name"]}'))
            put(path,b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in rows))
        rows=list(map(json.loads,path.read_bytes().splitlines()));keys={r["geometry"] for r in rows}
        assert len(rows)==len(keys)==100 and not keys.intersection(forbidden)
        assert Counter(r["tier"] for r in rows)=={f"H{k}":25 for k in range(1,5)}
        assert all(gen.geometry(r["grid"])==r["geometry"] for r in rows)
        forbidden.update(keys);banks[path.name]=dict(sha256=digest(path),seed=seed,count=100)
    put(folder/"manifest.json",encode(dict(banks=banks,excluded_prior=digest(source),additional_sources=comparison,plan=digest(PLAN))))
    reg=dict(family=family,id=selection["winner"],parameters=selection["parameters"],parent=digest(prior),
             plan=digest(PLAN),qualification=digest(report/"decision.json"),selection=digest(report/"selection.json"),
             source=dict(selection["hashes"]),routine=digest(HERE/"transfer_selected.py"),
             entry=digest(HERE/"selected_policy_entry.py"),banks=digest(folder/"manifest.json"))
    put(HERE/f"wave{wave}-candidates.json",encode(reg))
    return reg


class Actors:
    def __init__(self,registration):
        sys.path.insert(0,str(HERE/"survey"))
        self.actor=importlib.import_module(MODULES[registration["family"]])
        from global_atlas import parent
        self.parent=parent();self.parameters=self.actor.options()[registration["id"]]
        assert list(self.parameters)==registration["parameters"]

    def scores(self,view,pair,mode):
        if mode=="first":return self.parent.adjust(view,pair)
        return self.actor.scores(view,pair,self.parameters)[0]


def decide(wave,family):
    stats={}
    for label in ("dev","1","2","3","4"):
        files=sorted((HERE/f"transfer-runs-{wave}"/label).glob("*.json"))
        logs=[json.loads(p.read_bytes()) for p in files]
        assert len(logs)==len({r["geometry"] for r in logs})==100
        assert all(r["registration"]==digest(HERE/f"wave{wave}-candidates.json") for r in logs)
        if label=="dev":
            old={r["geometry"]:r["actions"] for r in map(json.loads,(HERE/"first-central/first/dev.jsonl").read_bytes().splitlines())}
            assert all(r["runs"]["first"]["actions"]==old[r["geometry"]] for r in logs)
        pairs=[[r["runs"][m]["outcome"]=="SUCCESS" for m in ("first",family)] for r in logs]
        stats[label]=dict(first=sum(a for a,b in pairs),candidate=sum(b for a,b in pairs),
                          rescued=sum(b and not a for a,b in pairs),lost=sum(a and not b for a,b in pairs))
    delta=[stats[k]["candidate"]-stats[k]["first"] for k in ("1","2","3","4")]
    promoted=sum(delta)>=4 and min(delta)>=-4 and stats["dev"]["candidate"]>=87
    put(HERE/f"wave{wave}-decision.json",encode(dict(scores=stats,promoted=family if promoted else None,
        parent_dev_exact=100,registration=digest(HERE/f"wave{wave}-candidates.json"))))
    print(stats,promoted,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("family",choices=MODULES);p.add_argument("phase")
    a=p.parse_args();wave=POLICIES["families"][a.family]["wave"]
    if a.phase=="register":prepare(a.family)
    elif a.phase=="decide":decide(wave,a.family)
    else:
        reg=json.loads((HERE/f"wave{wave}-candidates.json").read_bytes())
        assert reg["routine"]==digest(HERE/"transfer_selected.py") and reg["banks"]==digest(HERE/f"transfer-banks-{wave}/manifest.json")
        assert all(digest(HERE/n)==h for n,h in reg["source"].items())
        ctrl=Actors(reg)
        for block in a.phase.split(","):trial(block,ctrl,("first",a.family),f"transfer-banks-{wave}",f"transfer-runs-{wave}",f"wave{wave}-candidates.json")
