"""Bind only confirmed input coordinates before installing the A/B positive read list."""
import outlets112 as o
from outlets112 import *
def local_rx(label,budget=65536):
    require(label in ('W1','A11'),'on-policy primary only')
    return verified_transfer(ON/label,R28 if label=='W1' else R34,budget)
def checked(k):
    for n in (65536,131072):
        for label in ('W1','A11'):require(local_rx(label,n)==transfer_input(label,n),'origin')
    require(actor(k) in (PARENT25,local_rx('W1'),local_rx('A11')),'transfer')
if __name__=='__main__':
    F_CODE.append(Path(__file__))
    mode=sys.argv[2]
    for k in sys.argv[1].split(','):
        checked(k)
        with patch.object(o,'transfer_input',local_rx):
            if mode=='run':prep_reg(k);run_pair(Path(__file__),FEED/k,[k])
            elif mode!='check':work_outlet(k,mode)
            else:print(k,actor(k))
