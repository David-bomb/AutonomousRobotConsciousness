"""Prioritize registered full-start testing following a positive primary held result."""
import json,subprocess,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent
def job(*args):return subprocess.Popen([sys.executable,'-B','-u',str(P/'cold.py'),*args])
def main():
    assert json.loads((P/'causal-assessment.json').read_bytes())['held']['prospective']
    marker=P/'.priority-cold';marker.touch()
    for bank in ('pick','first','second'):
        if (P/f'cold-{bank}-results.json').exists():continue
        a=job('run',bank,'--offset','0','--stride','2')
        while not (P/'terminal-scale.json').exists():time.sleep(5)
        b=job('run',bank,'--offset','1','--stride','2')
        if a.wait() or b.wait():raise RuntimeError(bank)
        if job('summarize',bank).wait():raise RuntimeError('summarize '+bank)
    marker.unlink(missing_ok=True)
if __name__=='__main__':main()
