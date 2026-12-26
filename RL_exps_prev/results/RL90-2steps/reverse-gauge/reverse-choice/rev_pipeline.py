"""Run independent collection lanes, fit, selection and freeze. Held rides require separate release."""
from pathlib import Path
import subprocess,sys,time
HERE=Path(__file__).resolve().parent
def child(script,*args):
    log=HERE/('job-'+script+'-'+'-'.join(map(str,args))+'.log')
    with log.open('ab') as out:
        return subprocess.Popen([sys.executable,'-X','utf8','-B',str(HERE/(script+'.py')),*map(str,args)],stdout=out,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
def check(ps):
    for p in ps:
        if p.wait():raise RuntimeError(p.args)
def main():
    if sys.argv[1:2]==['held']:
        from rev_banks import DEST,sha
        assert sha(HERE/'seal.json')==sha(DEST/'seal.json')
        check([child('rev_pipeline','held-lane',s,i) for s in ('hold-1','hold-2') for i in (0,1)]);return
    if sys.argv[1:2]==['held-lane']:
        s,i=sys.argv[2:];check([child('rev_trials',s,i,2)]);check([child('rev_verify',s,i,2)]);return
    while len(list((HERE/'branches').glob('fit-*.json')))<3200:time.sleep(10)
    check([child('rev_data','val',i,4) for i in range(4)]);check([child('rev_fit')])
    check([child('rev_trials','pick',i,4) for i in range(4)]);check([child('rev_trials','freeze')])
if __name__=='__main__':main()
