"""Independent train-source checks, released only after the corresponding completed training manifests."""
from pathlib import Path
import subprocess,sys,time
HERE=Path(__file__).resolve().parent
def call(script,*args):
    with (HERE/('audit-'+script+'-'+'-'.join(args)+'.log')).open('ab') as out:
        subprocess.run([sys.executable,'-B',str(HERE/(script+'.py')),*args],stdout=out,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
def wait(f):
    while not f():time.sleep(12)
def main():
    wait(lambda:len(list((HERE/'branches').glob('fit-*.json')))==1600)
    call('hard_verify','training','fit')
    wait(lambda:len(list((HERE/'branches').glob('student-*.json')))==200)
    call('hard_verify','training','student');call('hard_onpolicy')
    wait(lambda:(HERE/'fit.json').is_file())
    call('hard_verify','training','val');call('hard_verify','training','extension');call('hard_results','training')
if __name__=='__main__':main()
