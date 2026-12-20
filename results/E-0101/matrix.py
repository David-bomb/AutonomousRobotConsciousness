"""Исполнение зарегистрированных конфигураций с восстановлением завершённых блоков."""
import json
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
METHODS=("sarsa","ppo","grpo","reinforce","q")
RUNS=[(schedule,lr) for schedule in ("course","mixed") for lr in ("normal","low")]


def candidate_names(method, *, full=True):
    """Сохранять порядок регистрации, в том числе при равенстве метрик dev."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    names=[f"{method}-{s}-{lr}" for s,lr in RUNS]
    if method=="sarsa":
        names.append("sarsa-retention-low")
    names.append(f"{method}-families")
    if full:
        names.extend({
            "sarsa": ["sarsa-local-detours","sarsa-mixed-normal-feasible","sarsa-mixed-low-feasible","sarsa-families-feasible"],
            "q": ["q-replay-control","q-replay-achieved","q-service-adaptive"],
            "grpo": ["grpo-adaptive-distance"],
            "reinforce": ["reinforce-service-course"],
        }.get(method, ()))
    return names


def main(method):
    from course import verified_result
    assert method in METHODS
    for schedule,lr in RUNS:
        folder=HERE/f"{method}-{schedule}-{lr}"
        if not (folder/"result.json").exists():
            subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"course.py"),method,schedule,lr],check=True)
    stats={}
    for schedule,lr in RUNS:
        key=f"{method}-{schedule}-{lr}"
        r=verified_result(key)
        stats[key]={k:r[k] for k in ("eligible","score","failed_stage","blocks") if k in r}
    print(json.dumps(stats),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
