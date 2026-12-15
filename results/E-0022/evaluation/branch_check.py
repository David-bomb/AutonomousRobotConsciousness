"""Проверка двух записанных точек Q01p без открытия банка или запуска среды."""
from pathlib import Path
import hashlib
import json
import numpy as np

Q=Path(__file__).resolve().parents[1]
R=Q/"runs/Q01p"


def audit(case_id, index):
    log=R/f"case-{case_id:04}.json"
    tensor=log.with_suffix(".npz")
    case=json.loads(log.read_bytes())
    item=case["states"][index]
    step=item["step"]
    prefix=case["rollin_moves"][:step]
    suffix=case["rollin_moves"][step:]
    a0=int(suffix[0])
    branches=item["branches"]
    control,=[b for b in branches if b["action"]==a0 and b["continuation"]==case["rollin"]]
    assert control["moves"]==suffix and control["status"]==case["rollin_status"]
    with np.load(tensor,allow_pickle=False) as t:
        mask=t["valid"][index]
        avg=t["returns"][index]
        actions=sorted({b["action"] for b in branches})
        assert actions==np.flatnonzero(mask).tolist()
        targets={}
        details=[]
        for action in actions:
            pair=sorted((b for b in branches if b["action"]==action),key=lambda b:b["continuation"])
            assert [b["continuation"] for b in pair]==[0,1]
            assert all(int(b["moves"][0])==action and len(b["moves"])==b["remaining_steps"] for b in pair)
            targets[action]=sum(b["reward"] for b in pair)/2
            assert abs(float(avg[action])-targets[action])<1e-6
            details.append({"action":action,"continuations":[{"n":b["continuation"],"status":b["status"],
                "remaining":b["remaining_steps"],"reward":b["reward"]} for b in pair]})
        return {"map":case["name"],"step":step,"prefix":prefix,"rollin":case["rollin"],"control_action":a0,
                "control_suffix_length":len(suffix),"control_status":control["status"],"matched_suffix":True,
                "branches":details,"mean_returns":targets,
                "files":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (log,tensor)}}


if __name__=="__main__":
    print(json.dumps([audit(0,2),audit(1,0)],indent=2))
