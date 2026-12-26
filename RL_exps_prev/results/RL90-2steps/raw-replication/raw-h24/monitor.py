import subprocess,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent
while not (P/'submitted.json').exists():
    status={str(f.name):len(list(f.glob('*.json'))) for f in P.iterdir() if f.is_dir() and (f.name=='parity' or f.name.startswith(('physical-','single-')))}
    note=f'Raw-H24 как единственный первичный. Прежние/новые реальные заезды {status}. Primary закрыто={(P/"primary-results.json").exists()}.'
    z=subprocess.run([sys.executable,'-B','-m','orchestrator','checkpoint','diplom-rl90-raw-replication','raw-h24',sys.argv[1],note],capture_output=True)
    print(z.returncode,flush=True)
    if z.returncode:break
    time.sleep(250)
