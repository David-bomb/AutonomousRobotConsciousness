"""Run the registered tests after their required input files have been written."""
import json,subprocess,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent
def wait_until(fn):
    while not fn():time.sleep(8)
def run(name,*args):
    subprocess.run([sys.executable,'-B','-u',str(P/(name+'.py')),*args],check=True)
def ready():
    f=list((P/'new-trips').glob('*.json'))
    return len(f)==2000 and sum(len(json.loads(i.read_bytes())['branches']) for i in f)==len(list((P/'new-scores').glob('*.json')))
wait_until(lambda:len(list((P/'historical').glob('*.json')))==129 and len(list((P/'supplement').glob('*.json')))==6)
run('analysis_joint','historical');wait_until(ready);run('analysis_joint','new')
run('physical','freeze')
if json.loads((P/'physical-gate.json').read_bytes())['prospective']:
    for bank in ('pick','first','second'):
        jobs=[subprocess.Popen([sys.executable,'-B','-u',str(P/'physical.py'),'run',bank,'--offset',str(j),'--stride','2']) for j in range(2)]
        assert all([j.wait()==0 for j in jobs])
        run('physical','summarize',bank)
