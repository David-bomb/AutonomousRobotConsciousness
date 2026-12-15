import subprocess,sys,time
from base import P
while not (P/'submitted.json').exists():
    stages={n:(P/n).exists() for n in ('banks.json','witness-summary.json','natural-summary.json','independent-check.json','delivery.json')}
    counts={n:len(list((P/n).glob('*.json'))) for n in ('witnesses','natural')}
    z=subprocess.run([sys.executable,'-B','-m','orchestrator','checkpoint','diplom-rl90-witness-exit','last-frontier',sys.argv[1],str(stages)+' '+str(counts)],capture_output=True)
    if z.returncode:break
    time.sleep(250)
