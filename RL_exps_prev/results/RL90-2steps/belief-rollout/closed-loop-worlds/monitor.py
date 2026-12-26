import subprocess, sys, time
from pathlib import Path
p=Path(__file__).resolve().parent
while not (p/'submitted.json').exists():
    counts={n:len(list((p/n).glob('*.json'))) for n in ('pilot','predictions','held-audit')}
    msg=f'Публичные гипотезы и W9. {counts}, native={(p/"native/world_draw.dll").exists()}, split={(p/"rule.json").exists()}.'
    r=subprocess.run([sys.executable,'-B','-m','orchestrator','checkpoint','diplom-rl90-belief-rollout','closed-loop-worlds',sys.argv[1],msg],capture_output=True)
    print(r.returncode,flush=True)
    if r.returncode:break
    time.sleep(260)
