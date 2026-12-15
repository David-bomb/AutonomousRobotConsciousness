"""After the announced freeze and verified installation, drive each fixed held arm and its independent repeat."""
from pathlib import Path
import subprocess,sys
HERE=Path(__file__).resolve().parent
def child(script,*args):
    log=HERE/('heldjob-'+script+'-'+'-'.join(map(str,args))+'.log')
    with log.open('ab') as f:
        return subprocess.Popen([sys.executable,'-B',str(HERE/(script+'.py')),*map(str,args)],stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
def check(p):
    if p.wait():raise RuntimeError(p.args)
def main():
    if len(sys.argv)>1:
        s,i=sys.argv[1:];check(child('hard_trials',s,i,2));check(child('hard_verify',s,i,2));return
    from hard_banks import RUN,sha
    assert sha(HERE/'seal.json')==sha(RUN/'curriculum/hard-terminal/seal.json')
    ps=[child('hard_held_driver',s,i) for s in ('hold-1','hold-2') for i in (0,1)]
    for p in ps:check(p)
    check(child('hard_results','held'))
if __name__=='__main__':main()
