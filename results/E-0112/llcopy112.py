"""M-33. Preserve the actual LLDS producer, its own PPO and used data for both arms."""
from scope112 import *
import cutlist112
import drive_sources112 as drive,reference112 as fixed,usage112 as used
import anchorcopy112 as archive
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/llds-ppo-source'/digest(ENTRY)[:10]
KEY='llds-g32-ppo-s95002';TAG=KEY+'-262144'
def files():
    selected=set([ENTRY,Path(archive.__file__),Path(drive.__file__),Path(cutlist112.__file__),fixed.HERE,fixed.WORK/'verified.json',
                  fixed.WORK/'registration.json',used.HERE,X/'experience/registration.json',X/'experience/verified.json',X/'scope112.py'])
    for root in (drive.FIRST,drive.ppo112.PPO):
        r=root/'registration.json'
        require(read(root/'verified.json')['registration']==digest(r),'original')
        selected.update([r,root/'verified.json'])
        rec=read(r)
        bindings=rec['source'] if root==drive.FIRST else {**rec['inputs'],**rec['code']}
        for k,h in bindings.items():
            f=D/k;require(permitted(f)and not cutlist112.forbidden(f) and digest(f)==h,'registration '+k)
            selected.add(f)
    spec=read(drive.FIRST/'registration.json')['spec']
    require(spec['programs'][KEY]==[dict(budget=262144,group=32,method='llds',origin='ppo',seed=95002,status='planned')],'scope')
    proof=[]
    for arm in 'AB':
        selected.add(X/'experience'/arm/'selected.z')
        selected.update(drive.full_inputs(drive.FIRST,arm))
        selected.update(drive.parent_files(drive.FIRST,arm,TAG))
        selected.update([drive.FIRST/arm/'reports'/(KEY+'.json'),drive.FIRST/arm/'reads'/(KEY+'.json')])
        src=drive.FIRST/arm/TAG
        require(len(list(src.glob('gen-*/COMMIT')))==1,'single generation')
        meta,st,tape,stats=drive.fetch(drive.FIRST,arm,TAG,'groups',262144)
        parent,weights=drive.early_source(arm,'fam4',drive.ppo112.PPO)
        require(meta['identity']['parent']==parent==spec['basis']['parents']['ppo'][0] and
                drive.initial_weights(weights['net'])==meta['identity']['options']['initial']==spec['basis']['parents']['ppo'][1],'PPO origin')
        proof.append(dict(signed=drive.receipt(meta),end=meta['end'],config=meta['identity'],ppo=parent,ppo_state=drive.fingerprint(weights)))
    require(proof[0]==proof[1],'unpaired source')
    use={}
    for k in ('W1','A11'):
        p=used.DIR/(k+'.json');row=read(p)
        require(row['bank']==digest(X/'experience/verified.json') and row['implementation']==digest(used.HERE),'training use')
        matches=[(t,v) for t,v in row['selected'].items()if v['branch']==KEY]
        require(len(matches)==1 and all(not v['presented'] for n,v in row['actors'].items()if n.startswith('llds-') and n!=KEY),'one LLDS source')
        t,v=matches[0]
        require(v['group']==10 and v['member']==16 and v['steps']==23 and len(v['draws'])==8 and
                sum(v['draws'])==row['actors'][KEY]['presented']==(3936 if k=='W1'else 3894),'drawn example')
        use[k]=dict(task=t,record=v,usage=row['actors'][KEY])
        selected.add(p)
    require(use['A11']['task']==use['W1']['task'],'same observation')
    return sorted(selected),{KEY:proof[0],'consumed':use}
def check(mode):
    drive.torch.set_num_threads(1)
    with patch.multiple(archive,HERE=ENTRY,BASE=BASE,files=files):archive.check(mode)
if __name__=='__main__':check(sys.argv[1])
