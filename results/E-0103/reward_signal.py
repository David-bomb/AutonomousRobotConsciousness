"""Доля сравнений по финишу и только по длине на зарегистрированном коротком бюджете."""
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent


def profile(folder):
    groups=defaultdict(list)
    additional=defaultdict(int)
    previous_updates=0
    with (folder/"groups.jsonl").open(encoding="utf-8") as file:
        for line in file:
            group=json.loads(line)
            rides=group["rides"]
            wins=group["wins"]
            rewards=[r["actual_return"] for r in rides]
            if wins==0:
                kind="all_failed"
            elif wins<len(rides):
                kind="mixed_outcomes"
            elif group["varying"]:
                kind="all_finished_lengths_differ"
            else:
                kind="all_finished_equal_return"
            std=statistics.pstdev(rewards)
            mean=statistics.mean(rewards)
            peak=max(abs(r-mean)/(std+1e-4) for r in rewards)
            groups[kind].append((std,peak))
            additional[kind]+=group["updates"]-previous_updates
            previous_updates=group["updates"]
            if group["commands"]>=65536:
                break
    return {k:dict(n=len(v),updates=additional[k],median_return_std=statistics.median(s for s,_ in v),
                   median_max_abs_normalized_advantage=statistics.median(a for _,a in v)) for k,v in groups.items()}


if __name__=="__main__":
    result={str(g):profile(HERE/"runs"/f"grpo-g{g}-grpo-s95002") for g in (4,16,32)}
    (HERE/"grpo-reward-signal.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result["16"],flush=True)
