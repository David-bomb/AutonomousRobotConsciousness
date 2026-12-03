"""Run the registered training stages and stop at the sealed policy, before both held evaluations."""
from datetime import datetime,timezone
from pathlib import Path
import json,subprocess,sys,time
HERE=Path(__file__).resolve().parent
def count(tag):return len(list((HERE/'branches').glob(tag+'-*.json')))
def wait_until(fn,processes=()):
    while not fn():
        for p in processes:
            if p.poll() not in (None,0):raise RuntimeError((p.args,p.returncode))
        time.sleep(8)
def worker(script,*args):
    log=HERE/('job-'+'-'.join((script,*map(str,args)))+'.log')
    with log.open('ab') as stream:
        return subprocess.Popen([sys.executable,'-B',str(HERE/(script+'.py')),*map(str,args)],stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
def run(script,*args):
    p=worker(script,*args);code=p.wait()
    if code:raise RuntimeError((p.args,code))
def main():
    if not (HERE/'physical-budget-v2.json').exists():worker('hard_budget')
    wait_until(lambda:sum(count('fit-'+f'{j:03}') for j in range(4))==400)
    if not (HERE/'provisional-fit.json').exists():run('hard_fit','provisional')
    wait_until(lambda:count('fit')==1600)
    processes=[worker('hard_pipeline','labels',i) for i in range(4)]
    def select():
        ext=[19+6*j for j in range(24)];cutoff=datetime.now(timezone.utc)>=datetime(2026,11,28,11,15,tzinfo=timezone.utc)
        groups=[n for n in (0,12,24) if all(count('extension-'+f'{j:03}')==100 for j in ext[:n])]
        vs=[n for n in (4,8) if all(count('val-'+f'{j:03}')==100 for j in range(n))]
        if count('student')!=200 or not vs or (not cutoff and (max(groups)<24 or max(vs)<8)):return False
        if not (HERE/'physical-budget.json').exists():
            (HERE/'physical-budget.json').write_text(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),extension_shards=ext[:max(groups)],validation_shards=list(range(max(vs))),core_fit=1600,student_source=200,reason='complete at deadline' if cutoff else 'all prospective cohorts complete')),encoding='utf-8')
        return True
    wait_until(select,processes)
    if not (HERE/'fit.json').exists():run('hard_fit')
    children=[worker('hard_trials','pick',i,4) for i in range(4)]
    for p in children:
        if p.wait():raise RuntimeError(p.args)
    run('hard_trials','freeze')
if __name__=='__main__':
    if sys.argv[1:2]==['labels']:
        lane=int(sys.argv[2])
        guard=HERE/f'labels-{lane}.lock';done=HERE/f'labels-{lane}.done';failed=HERE/f'labels-{lane}.failed'
        try:guard.touch(exist_ok=False)
        except FileExistsError:
            while not done.exists() and not failed.exists():time.sleep(8)
            if failed.exists():raise RuntimeError(failed.read_text())
        else:
            try:
                for mode in ('student','val','extension'):run('hard_data',mode,lane,4)
                done.touch()
            except Exception as exc:
                failed.write_text(str(exc));raise
    else:main()
