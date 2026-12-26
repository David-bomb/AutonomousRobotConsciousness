"""Enforce exact parity before new physical starts and conditional confirmation after primary lock."""
import subprocess,sys,time
from common_run import *
def run(script,*args):subprocess.run([sys.executable,'-B','-u',str(P/(script+'.py')),*args],check=True)
def lanes(mode,bank):
    procs=[subprocess.Popen([sys.executable,'-B','-u',str(P/'rides.py'),mode,bank,'--offset',str(k),'--stride','2']) for k in range(2)]
    assert all([p.wait()==0 for p in procs])
while len(list((P/'parity').glob('*.json')))<300:time.sleep(8)
run('rides','parity-gate')
while not (P/'concurrent-check.json').exists():time.sleep(8)
for b in ('893355101','893355102'):lanes('run',b)
run('compare','primary')
if read(P/'primary-results.json')['passed']:
    for b in ('893355111','893355112','893355113','893355114','dev'):lanes('run',b)
    run('compare','confirmation')
for b in ('893355101','893355102'):lanes('one',b)
run('compare','single')
