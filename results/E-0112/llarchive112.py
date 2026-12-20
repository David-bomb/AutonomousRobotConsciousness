"""M-33. Archive the complete original input to the controlled W28 / A26 / R28 / R34 comparison."""
from scope112 import *
import cutlist112
import anchorcopy112 as arch,transfer112 as trans, llroutes112 as bank
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/llds-transfer-source'/digest(ENTRY)[:10]
OLD=bank.ROOT/'before/verified.json';CHANGE=bank.ROOT/'after/verified.json'
SEQUENCE=X/'checks/draw-sequences'/digest(X/'drawproof112.py')[:10]
def files():
    paths=set([ENTRY,Path(arch.__file__),Path(bank.__file__),Path(cutlist112.__file__),OLD,CHANGE,bank.ARCH/'manifest.json',
               X/'batchrunner112.py',X/'batchgate112.py',X/'drawproof112.py'])
    jobs={}
    info=read(CHANGE)['comparison']
    require(info['old']==read(OLD)['comparison']['old'] and info['fixed']==info['dynamic'] and
            len(info['impact'])==2 and info['coverage']['base']==info['coverage']['new']==31,'replacement')
    def include(p):
        for s in [p/'registration.json',p/'verified.json']:paths.add(s)
        require(read(p/'verified.json')['registration']==digest(p/'registration.json'),'signature '+name(p))
        for q,h in read(p/'registration.json')['source'].items():
            f=D/q;require(permitted(f)and not cutlist112.forbidden(f)and digest(f)==h,'registration '+q)
            paths.add(f)
    def stage(p,tag,kind,n,dev=False):
        paired=[]
        for arm in 'AB':
            d=p/arm/tag
            require(len(list(d.glob('gen-*/COMMIT')))==1,'ambiguous generation')
            paths.update(trans.parent_files(p,arm,tag))
            record=trans.fetch(p,arm,tag,kind,n)
            m=record[0]
            key=dict(receipt=trans.receipt(m),tag=tag,end=m['end'],parent=m['identity']['parent'],seed=m['identity']['seed'],budget=n,unit=kind)
            if dev:
                for f in ('dev.json','score.json'):
                    paths.add(d/f);paths.add(p/'sync'/arm/(tag+'-dev.json'))
                require(digest(d/'dev.json')==read(d/'score.json')['tape'],'assessment')
                key['dev']=digest(d/'dev.json')
            paired.append(key)
        require(paired[0]==paired[1],'paired '+tag)
        jobs[name(p)+'/'+tag]=paired[0]
    for p in (trans.HEAD,trans.PACKED,trans.LAYOUT,bank.ALTERNATE,bank.ORIGINAL):include(p)
    stage(*trans.w_parent('W1'),True)
    for p in (bank.ALTERNATE,bank.ORIGINAL):
        stage(p,bank.T,'groups',262144)
    for arm in 'AB':
        for root in (trans.LAYOUT,trans.PACKED):paths.update(trans.layout_files(arm,root))
        paths.add(trans.PACKED/arm/'selected.z')
        for k in ('native','goal'):paths.update((trans.PACKED/arm/k).iterdir())
    for k in ('W1','A11'):
        paths.add(SEQUENCE/(k+'.json'))
        for root in (trans.TX[k],trans.ON/k):
            include(root)
            for arm in 'AB':
                paths.update([root/arm/'done.json',root/arm/'read-set.json'])
            opt=read(root/'registration.json')['spec']
            if root==trans.TX[k]:
                for n in opt['sites']:stage(root,trans.tagfit(k,n),'updates',n,True)
            else:
                for c in opt['budgets']:
                    n=c['budget']
                    if n<=65536:stage(root,trans.tag(opt['name'],n),'groups',n,n==65536)
    return sorted(paths),jobs
def main(mode):
    trans.torch.set_num_threads(1)
    with patch.multiple(arch,BASE=BASE,files=files,HERE=ENTRY):arch.check(mode)
if __name__=='__main__':main(sys.argv[1])
