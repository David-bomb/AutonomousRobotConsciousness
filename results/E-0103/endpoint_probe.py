"""Проверка прогрессии сложности для двух направлений нарезки одной физически выполнимой дороги."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import torch

from endpoint_data import OUT, SIDES
from frontier_data import BANDS, FOLDER
from measure import event
from parent_tasks import OUT as PARENTS
from protocol import HERE, SEED, course, digest, read
from policy_impl import Navigator, batch


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    tasks=read(OUT/"tasks.json")
    bank=read(OUT/"train.json")
    assert digest(OUT/"train.json")==tasks["train"]
    parents=[item for group in tasks["parents"].values() for item in group]
    weights=HERE/"baselines"/f"grpo-{SEED}"/"weights.pt"
    original=read(weights.parent/"parent-train/rides.json")
    native={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    results={r["name"]:r for r in original}
    native_count=sum(results[native[p["native"]]["name"]]["success"] for p in parents)
    n=len(parents)
    assert tasks["width"]*10==n==110 and digest(weights)==read(PARENTS/"donor.json")["weights"]
    course.register(OUT/"probe-registration.json",dict(train=tasks["train"],tasks=digest(OUT/"tasks.json"),weights=digest(weights),
              gate="In each direction >=80% success at d2; rate at d2 minus native rate >=0.35. Otherwise review bank before training.",
              training_gate="if probe passes, paired GRPO G4. 60% matched short tasks, 20% full native, 10% historical skills, 10% failed retry (native fallback). Same predetermined distance order and source families in both arms.",
              budgets=[65536,131072,262144],extra="If prefix score >24 and above paired suffix at same budget, extend both to 524288 and run second seed up to best such budget.",
              script=digest(Path(__file__))))
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    evidence={}
    scores={}
    for side in SIDES:
        rows={r["task_id"]:r for r in bank[side]}
        levels={rows[tid]["name"]:BANDS[i] for p in parents for i,tid in enumerate(p[side])}
        assert len(levels)==len(rows)==n*5 and all("train" in name for name in levels)
        target=OUT/"probe"/side
        with patch.object(course,"note",event),patch.object(course.trainer,"tensors",lambda observations:batch(observations,"cpu")):
            course.evaluate(net,list(rows.values()),target,weights)
        tape=read(target/"rides.json")
        assert len(tape)==len(levels) and {r["name"] for r in tape}==levels.keys()
        wins=Counter(levels[r["name"]] for r in tape if r["success"])
        counts=Counter(levels.values())
        assert set(counts.values())=={n}
        wins["native"]=native_count
        scores[side]=wins
        evidence[side]=digest(target/"rides.json")
    gate=all(v["d2"]/n>=.80 and (v["d2"]-native_count)/n>=.35 for v in scores.values())
    course.register(OUT/"probe-result.json",dict(n=n,wins=scores,tapes=evidence,gate=gate,registration=digest(OUT/"probe-registration.json"),
                    native_tape=digest(weights.parent/"parent-train/rides.json")))
    print("train donor",n,scores,"gate",gate,flush=True)


if __name__=="__main__":
    main()
