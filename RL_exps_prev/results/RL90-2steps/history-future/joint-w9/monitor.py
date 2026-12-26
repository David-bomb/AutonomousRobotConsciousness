import subprocess,sys,time
from pathlib import Path
p=Path(__file__).resolve().parent
while not (p/'submitted.json').exists():
    counts={n:len(list((p/n).glob('*.json'))) for n in ('historical','new-trips','new-scores','physical-pick','physical-first','physical-second')}
    note=f'Совместная проверка прошлого и будущего W9. {counts}; cold-seal={(p/"selection.json").exists()}, published={(p/"export-check.json").exists()}.'
    z=subprocess.run([sys.executable,'-B','-m','orchestrator','checkpoint','diplom-rl90-history-future','joint-w9',sys.argv[1],note],capture_output=True)
    print(z.returncode,flush=True)
    if z.returncode:break
    time.sleep(250)
