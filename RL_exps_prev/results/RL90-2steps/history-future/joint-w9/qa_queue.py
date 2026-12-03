"""Use the first freed collection slot for independent checks and serial timing probes."""
import json,subprocess,sys,time,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
def wait_for(f):
    while not f():time.sleep(10)
def run(name,*args):
    subprocess.run([sys.executable,'-B','-u',str(P/(name+'.py')),*args],check=True)
def main():
    order=[100*b+j+25*t for j in range(25) for b in range(20) for t in (range(4) if (j+b)%2==0 else reversed(range(4)))]
    wait_for(lambda:all((P/'new-trips'/f'{i:04}.json').exists() for i in order[::2]))
    (P/'qa-started.json').write_text('{"slot":1}\n')
    stages=[]
    try:
        for folder in ('historical','supplement'):
            run('verify',folder);stages.append('verify '+folder)
        run('cost');stages.append('cost')
        for mode in ('wave9','old','strict-H1','joint-H24','raw-H24'):
            run('runtime_probe',mode);stages.append('timing '+mode)
        wait_for(lambda:(P/'physical-gate.json').exists())
        for mode in ('real','new-scores'):
            run('verify',mode);stages.append('verify '+mode)
        run('mechanism');stages.append('mechanism')
    except Exception:
        (P/'qa-incident.json').write_text(json.dumps(dict(finished=stages,traceback=traceback.format_exc())));raise
    finally:
        (P/'qa-slot-released.json').write_text(json.dumps(stages))
if __name__=='__main__':main()
