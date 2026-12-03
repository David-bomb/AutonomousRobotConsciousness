"""Complete the frozen comparison using two single-threaded physical workers."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,subprocess,sys,time

HERE=Path(__file__).resolve().parent
def run(script,*args):
    subprocess.run([sys.executable,'-B','-u',str(HERE/script),*args],check=True)
def ready(name):return (HERE/name).is_file()
def wait(names):
    while not all(ready(n) for n in names):time.sleep(2)
def main():
    wait(['cal-effect.summary.json','cal-effect-tail.summary.json','cal-retained.summary.json'])
    if not ready('freeze.json'):run('choose_release.py','cal-full','cal-gated','cal-retained','cal-effect','cal-effect-tail')
    print('FROZEN',json.loads((HERE/'freeze.json').read_bytes())['policy'],flush=True)
    def first():
        if not ready('held-first.summary.json'):run('evaluate_frozen.py','first')
        if not ready('smoke-summary.json'):run('smoke.py')
        run('seal_entry.py')
    def second():
        if not ready('held-second.summary.json'):run('evaluate_frozen.py','second')
        if not ready('final-causal.summary.json'):run('evaluate_frozen.py','fit')
        wait(['held-first.summary.json']);run('validate.py','held-first','held-second','final-causal','teacher-options');run('proof_check.py')
    with ThreadPoolExecutor(max_workers=2) as pool:
        work=[pool.submit(first),pool.submit(second)]
        for f in work:f.result()
    run('compare.py','training-comparison','ordinary-train','full-option-fit','option-paired');run('report.py');run('delivery.py','manifest');print('READY FOR EXPORT',flush=True)
if __name__=='__main__':main()
