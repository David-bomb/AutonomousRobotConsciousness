"""Resume the preregistered stages from saved atomic branch files."""
import json,subprocess,sys,time
from pathlib import Path
p=Path(__file__).resolve().parent
def launch(script,*args):
    return subprocess.Popen([sys.executable,'-B','-u',str(p/script),*args])
def run(script,*args):
    proc=launch(script,*args)
    if proc.wait():raise RuntimeError((script,args,proc.returncode))
def main():
    ids=json.loads((p/'scale.json').read_bytes())['ids']
    while any(not (p/'predictions'/(k+'.json')).exists() for k in ids):time.sleep(8)
    if not (p/'rule.json').exists():run('analysis.py','fit')
    if not (p/'matched-rule.json').exists():run('matched.py','fit')
    if not (p/'causal-assessment.json').exists():run('analysis.py','assess')
    if not (p/'matched-assessment.json').exists():run('matched.py','assess')
    audit=launch('check_hyp.py','predictions') if not (p/'predictions-audit.json').exists() else None
    if not (p/'terminal-scale.json').exists():
        run('terminal.py','pilot');run('terminal.py','scale')
    if audit is not None and audit.wait():raise RuntimeError('independent audit')
    plan=json.loads((p/'terminal-scale.json').read_bytes())
    if plan['estimate_minutes_selected']>75:
        print('minimum full-terminal scope exceeds prespecified budget',flush=True);return
    left=launch('terminal.py','full','--offset','0','--stride','2')
    right=launch('terminal.py','full','--offset','1','--stride','2')
    if left.wait() or right.wait():raise RuntimeError('terminal production')
    run('terminal.py','fit');run('terminal.py','assess')
if __name__=='__main__':main()
