from datetime import datetime,timezone
from common import HERE,read,write,sha
from controller import CONFIG

def main():
    term=read(HERE/'terminal-fit.json');assert term['counts']['states']==min(192,len(read(HERE/'terminal-order.json')))
    names=('controller.py','features.py','search.py','common.py','ranking.py','physical.py','freeze.py','selection-plan.md',
           'joint.dll','weights.json','fit-manifest.json','terminal-fit.json','terminal-order.json','plan.md','terminal_plan.md','banks.json')
    rec=dict(time_utc=datetime.now(timezone.utc).isoformat(),fixed_modes=list(CONFIG),files={k:sha(HERE/k) for k in names})
    dest=HERE/'pick-lock.json'
    if dest.exists():assert read(dest)['files']==rec['files']
    else:write(dest,rec)
    print('locked pick',sha(dest),flush=True)
if __name__=='__main__':main()
