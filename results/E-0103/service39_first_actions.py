"""Сигнал за первый поворот на учебном курсе сервисов, без направления-подсказки."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import math
import torch

from early_family39 import LEADER
from protocol import HERE,course,digest,read
from rollout_values import eight
from train_policy_drift import network

OUT=HERE/"service39-actions"
BASE=HERE/"service39-inspection/initial39"


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    source=HERE/"service-bridge/train.json"
    assert read(BASE/"report.json")["turn1"]["sha"]==digest(BASE/"turn1.json")
    rows=read(source)["turn1"]
    previous=read(BASE/"turn1.json")
    spec=dict(code=digest(Path(__file__)),actor=digest(LEADER/"weights.pt"),source=digest(source),
              reference=digest(BASE/"turn1.json"),scorer=digest(HERE/"rollout_values.py"),
              design="All 259 released turn1 train maps. Compare all eight first commands, continuing "
              "immediately with the single native greedy policy. If no first action helps, evaluate "
              "all eight second commands for every surviving first command. All continuations terminate "
              "in the ordinary physical environment. Count physical costs including duplicated prefixes. "
              "Compute total T=.25 first-action probability of eventual success WITH GREEDY suffix. "
              "Keep separate from probabilities of full stochastic episodes. If >=100 parents have "
              "achievable reward after one decision and <5 expected first-action hits across one draw per "
              "parent, consider a paired training-only exploration comparison. No use of private resources "
              "or oracle in action selection or student features.")
    course.register(OUT/"registration.json",spec)
    net=network(LEADER/"weights.pt")
    counts=defaultdict(Counter)
    rates=defaultdict(list)
    hashes={}
    for row,old in zip(rows,previous,strict=True):
        if (HERE/"verified-target.json").exists():return
        assert "train" in row["name"] and row["name"]==old["name"] and not old["success"]
        tid=row["task_id"]
        dest=OUT/"cases"/(tid+".json")
        if not dest.exists():
            cache={}
            _,root=eight(net,row,"",cache)
            assert root["rides"][root["greedy"]]==old
            children={}
            if not any(z["success"] for z in root["rides"]):
                for i,z in enumerate(root["rides"]):
                    if z["steps"]>1:
                        _,children[str(i)]=eight(net,row,str(i),cache)
            course.register(dest,dict(root=root,children=children))
        hashes[tid]=digest(dest)
        point=read(dest)
        root=point["root"]
        assert root["rides"][root["greedy"]]==old
        winners=[i for i,z in enumerate(root["rides"]) if z["success"]]
        later=[z for c in point["children"].values() for z in c["rides"]]
        p=sum(math.exp(root["old"][i]) for i in winners)
        assert abs(sum(map(math.exp,root["old"]))-1)<1e-5
        for key in ("all",row["required"]):
            counts[key].update(parents=1,one=bool(winners),two=any(z["success"] for z in later),
                    trips=8+len(later),commands=sum(z["steps"] for z in root["rides"]+later),
                    first_action_mass=p,expected_G4=1-(1-p)**4,expected_G32=1-(1-p)**32)
            if winners: rates[key].append(p)
    assert counts["all"]["parents"]==259
    totals={k:dict(**v,median_p_when_any=median(rates[k]) if rates[k] else None) for k,v in counts.items()}
    c=counts["all"]
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),totals=totals,files=hashes,
                         eligible=c["one"]>=100 and c["first_action_mass"]<5))
    print(totals,flush=True)


if __name__=="__main__":main()
