"""Complete physical mechanism checks and verify the published ABI in a fresh interpreter."""
import hashlib,json,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent;DST=Path('C:/Users/David/University/Diplom/results/RL90-2steps/belief-rollout/closed-loop-worlds')
def run(file,*args):subprocess.run([sys.executable,'-B','-u',str(P/file),*args],check=True)
def main():
    if not (P/'equal-cold-assessment.json').exists():
        for part in ('0','1'):run('equal_cold.py','run','pick','--offset',part,'--stride','2')
        run('equal_cold.py','report')
    for bank in ('pick','first','second'):
        if not (P/f'once-{bank}-audit.json').exists():run('first_only.py',bank)
    if not (P/'runtime-cost.json').exists():run('cost.py')
    proc=subprocess.run([sys.executable,'-B','-u',str(DST/'runtime_smoke.py'),'check'],check=True,capture_output=True,text=True)
    assert 'ordinary independent pairs: 32 changed: 16' in proc.stdout
    check=dict(passed=True,directory=str(DST),ordinary_pairs=32,known_action_changes=16,seal=hashlib.sha256((DST/'seal.json').read_bytes()).hexdigest(),stdout=proc.stdout.strip())
    (P/'published-smoke-check.json').write_text(json.dumps(check,indent=2));print(check,flush=True)
if __name__=='__main__':main()
