"""Schedule independent terminal verification, the prospective gate and fixed world-count sensitivity."""
import datetime,json,subprocess,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent
def read(n):return json.loads((P/n).read_bytes())
def job(script,*args):return subprocess.Popen([sys.executable,'-B','-u',str(P/script),*args])
def finish(proc):
    if proc.wait():raise RuntimeError('numerical child failed '+str(proc.args))
def wait_primary_checks():
    while not (P/'published-smoke-check.json').exists():time.sleep(5)
def run():
    while not (P/'terminal-assessment.json').exists():time.sleep(4)
    audit=job('check_terminal.py') if not (P/'terminal-audit.json').exists() else None
    direct=read('terminal-assessment.json')['held']
    if direct['prospective']:
        finish(job('terminal_cold.py','freeze'))
        wait_primary_checks()
        for bank in ('pick','first','second'):
            aa=job('terminal_cold.py','run',bank,'--offset','0','--stride','2')
            if audit is not None:finish(audit);audit=None
            bb=job('terminal_cold.py','run',bank,'--offset','1','--stride','2')
            finish(aa);finish(bb);finish(job('terminal_cold.py','report',bank))
    now=datetime.datetime.now(datetime.timezone.utc);remaining=(datetime.datetime(2026,11,28,12,24,25,tzinfo=datetime.timezone.utc)-now).total_seconds()/60
    estimated=read('scale.json')['seconds']/32*1.5*324/60
    assert estimated<=60
    (P/'world-count-scheduling.json').write_text(json.dumps(dict(utc=now.isoformat(),remaining_minutes=remaining,estimate_sequential_minutes=estimated,original_40_minute_condition=remaining>=40,additional_request='Director explicitly requested 2/4/8 decision stability after primary results. Same cases, thresholds and proposal distribution.'),indent=2))
    if audit is not None:finish(audit)
    aa=job('world_count.py','run','--offset','0','--stride','2')
    wait_primary_checks()
    bb=job('world_count.py','run','--offset','1','--stride','2')
    finish(aa);finish(bb);finish(job('world_count.py','report'))
if __name__=='__main__':run()
