"""Исполнение зарегистрированных конфигураций с восстановлением завершённых блоков."""
import json
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
METHODS=("sarsa","ppo","grpo","reinforce","q")
RUNS=[(schedule,lr) for schedule in ("course","mixed") for lr in ("normal","low")]


def main(method):
    assert method in METHODS
    for schedule,lr in RUNS:
        folder=HERE/f"{method}-{schedule}-{lr}"
        if not (folder/"result.json").exists():
            subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"course.py"),method,schedule,lr],check=True)
    stats={}
    for schedule,lr in RUNS:
        key=f"{method}-{schedule}-{lr}"
        r=json.loads((HERE/key/"result.json").read_bytes())
        stats[key]={k:r[k] for k in ("eligible","score","failed_stage","blocks") if k in r}
    print(json.dumps(stats),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
