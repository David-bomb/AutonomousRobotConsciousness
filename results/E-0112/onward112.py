"""M-12. Verify receiver compatibility for matched courses and R34 rate transfers."""
from atomic112 import *
import drive_matched112 as cand,drive_outlets112 as transfer
GUARD_FILES=[Path(__file__),SAFETY/'verified.json',X/'atomic112.py']
def confirm():
    require(read(SAFETY/'verified.json')['registration']==digest(SAFETY/'registration.json'),'guard tests')
    require(all(not r['guarded']['changed']for r in read(SAFETY/'verified.json')['tests'].values()),'negative controls')
def get_matched(f,t):
    # Reconcile the just-closed local generation against both independent receipts.
    a=fetch(f.parent.parent,f.parent.name,f.name,'groups',t['budget'])
    require(a[0]['identity']==t,'identity')
    return a
def step(k,mode):
    confirm()
    if k=='peak':
        transfer.checked(k)
        transfer.F_CODE.extend(GUARD_FILES+[Path(transfer.__file__)])
        with patch.object(transfer.o,'transfer_input',transfer.local_rx),patch.object(transfer.o,'install',install_safe):
            if mode=='run':transfer.prep_reg(k);run_pair(Path(__file__),transfer.FEED/k,[k])
            else:transfer.work_outlet(k,mode)
    elif k in cand.TRACK:
        with patch.object(cand,'C_MATCH',cand.C_MATCH+GUARD_FILES),patch.object(cand,'install',install_safe),patch.object(cand,'obtain',get_matched):
            if mode=='run':cand.setup_learning(k);run_pair(Path(__file__),cand.MATCH/k,[k])
            else:cand.study(k,mode)
    else:raise ValueError(k)
if __name__=='__main__':
    for k in sys.argv[1].split(','):step(k,sys.argv[2])
