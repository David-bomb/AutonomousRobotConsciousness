"""Assemble the report after all causal/prediction checks and authorized physical banks finish."""
import subprocess,sys,time,json
from pathlib import Path
P=Path(__file__).resolve().parent
def run(name,*args):
    subprocess.run([sys.executable,'-B','-u',str(P/(name+'.py')),*args],check=True)
def main():
    while not (P/'physical-gate.json').exists() or not (P/'qa-slot-released.json').exists():time.sleep(10)
    assert not (P/'qa-incident.json').exists()
    if not (P/'freeze.json').exists():run('physical','freeze')
    if json.loads((P/'physical-gate.json').read_bytes())['prospective']:
        while not (P/'second-results.json').exists():time.sleep(10)
    run('assessment');run('report');run('publish','manifest')
    print('ready for dual-copy verification',flush=True)
if __name__=='__main__':main()
