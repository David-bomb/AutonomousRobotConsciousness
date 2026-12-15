"""Сигнал обычных стохастических групп на трёх уровнях одной учебной геометрии."""
from collections import Counter, defaultdict
from pathlib import Path
import torch

from early_family39 import LEADER
from orientation_exploration import collect
from protocol import HERE,course,digest,read
from train_policy_drift import network

OUT=HERE/"service39-groups"


def main():
    torch.set_num_threads(1)
    source=HERE/"service-bridge/train.json"
    sets=read(source)
    raw=read(HERE/"train-pools.json")
    pools={k:{v["parent"]:v for v in sets[k]} for k in ("turn1","turn2")}
    pools["original"]={v["name"]:v for k in ("4","5") for v in raw[k] if v["required"]}
    names=sorted(pools["turn1"])
    assert len(names)==259 and pools["turn1"].keys()==pools["turn2"].keys() and set(names)<=pools["original"].keys()
    spec=dict(code=digest(Path(__file__)),actor=digest(LEADER/"weights.pt"),source=digest(source),
              old=digest(HERE/"train-pools.json"),first=digest(HERE/"service39-actions/result.json"),
              collector=digest(HERE/"orientation_exploration.py"),parent_names=names,T=.25,
              design="Frozen first online39 on CPU. 16 complete independent physical attempts per training "
              "geometry and level with shared uniform streams by parent and attempt across levels. "
              "Pair turn1, turn2 and original on 259 training parents. Tabulate mixed terminal outcomes "
              "and nonconstant returns for all four consecutive G4 subgroups per parent and one G16. "
              "Allow an ordinary online GRPO curriculum pair if turn1 has >=40 parents with both outcomes "
              "and at least twice as many such parents as the native s4/s5 rows. No forced interventions.")
    course.register(OUT/"registration.json",spec)
    net=network(LEADER/"weights.pt")
    counts=defaultdict(Counter)
    receipts={}
    for i,name in enumerate(names):
        if (HERE/"verified-target.json").exists():return
        seeds=[f"E103/service39/{name}/{j}" for j in range(16)]
        f=OUT/"cases"/(name+".json")
        if not f.exists():
            course.register(f,{k:collect(net,table[name],seeds) for k,table in pools.items()})
        receipts[name]=digest(f)
        for k,runs in read(f).items():
            row=pools[k][name]
            assert all(q["name"]==row["name"] and q["shortest"]==row["feasible_length"] for q in runs)
            assert all(q["geometry"]==pools["original"][name]["geometry"] for q in runs)
            assert len(runs)==16
            for tag in (k,k+"-"+row["required"][0]):
                ctr=counts[tag]
                ctr.update(parents=1,trips=len(runs),commands=sum(q["steps"] for q in runs),
                           first=sum(q["services"].startswith(row["required"][0]) for q in runs),
                           wins=sum(q["success"] for q in runs),returns=sum(q["actual_return"] for q in runs))
                for g in (4,16):
                    for j in range(0,16,g):
                        part=runs[j:j+g]
                        wins=sum(q["success"] for q in part)
                        ctr[f"groups{g}"]+=1
                        ctr[f"mixed{g}"]+=int(0<wins<g)
                        ctr[f"variable{g}"]+=int(len({q["actual_return"] for q in part})>1)
        if i%50==49: print(i+1,[(k,counts[k]["mixed16"]) for k in pools],flush=True)
    eligible=counts["turn1"]["mixed16"]>=max(40,2*counts["original"]["mixed16"])
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),files=receipts,
                    counts=dict(counts),eligible=eligible))
    print({k:dict(counts[k]) for k in pools},eligible,flush=True)


if __name__=="__main__":main()
