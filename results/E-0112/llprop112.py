"""M-33. Propagate two changed expert trajectories on isolated matched branches.
The A11 locked-goal control copies only training indices at the same update numbers.
"""
from scope112 import *
import cutlist112
import llarchive112 as ar,llpack112 as data,transfer112 as on,cross112 as tx
import safeexec112 as guards,batchgate112 as gate,contextlib,io,numpy as np
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/llds-transfer-fit'/digest(ENTRY)[:10]
PROOF=data.BASE/'verified.json'; ORIG=tx.now_bank; PICK=tx.Batch.pick
SITES=[('offline','W1'),('offline','A11'),('fixed','A11'),('online','W1'),('online','A11')]
def prior(stage,label):return X/('online' if stage=='online'else 'cross')/label
def args_for(stage,label):
    groups={'W1':BASE/'offline/W1','A11':BASE/('fixed'if stage=='fixed'else'offline')/'A11'}
    return groups,BASE/'online',BASE/stage/label
def data_files(arm,label):
    files=[PROOF,*tx.fileset(data.BASE/'bank'/arm,'native')]
    if label=='A11':files+=tx.layout_files(arm,tx.PACKED)+tx.fileset(tx.PACKED/arm,'goal')
    return files
def native(arm,kind):
    if kind=='goal':return ORIG(arm,kind)
    require(kind=='native','bank kind')
    return tx.Samples(data.BASE/'bank'/arm,kind,read(PROOF)['data'][kind])
def offline_tape(path,arm,label):
    cfg=read(path/'registration.json')['spec']
    require(read(path/'verified.json')['registration']==digest(path/'registration.json'),'donor registration')
    start=0 if label=='W1'else 8192
    for b in cfg['sites']:
        m,s,lines,info=tx.fetch(path,arm,tx.tagfit(label,b),'updates',b)
        require(m['identity']['start_step']==start and m['identity']['stage']==label and m['identity']['inputs']==[
             cfg['banks']['native']['file'],cfg['banks'].get('goal',{}).get('file')],'sites')
        samples=[json.loads(line)for line in lines.splitlines()]
        require([r['step']for r in samples]==list(range(start+1,b+1)),'draw order')
        idx=np.asarray([r['indices']for r in samples],dtype='<i8')
        require(idx.shape==(b-start,96) and sha(idx.tobytes())==info['draw_hash'],'draw hash')
        yield m,s,samples,idx
        start=b
def plan(arm):return BASE/'draws'/arm/'positions.npz'
def map_indices():
    info=data.verified();n0=info['reference']['states'];n1=info['native']['states'];n=info['goal']['states']
    before=prior('offline','A11');after=BASE/'offline/A11'
    for k in (before,after):require(read(k/'registration.json')['spec']['banks']['goal']==info['goal'],'goals')
    for arm in 'AB':
        a,b=[np.concatenate([part[3] for part in offline_tape(home,arm,'A11')])for home in (before,after)]
        require(a.shape==b.shape==(16384,96),'all positions')
        goal=a[:,48:]-n0
        require(np.all((goal>=0)&(goal<n)) and np.all((b[:,48:]>=n1)&(b[:,48:]<n1+n)),'goal range')
        delta=int(np.count_nonzero(goal!=b[:,48:]-n1))
        require(delta>0,'no reordered goals')
        buf=io.BytesIO();np.savez_compressed(buf,natural=b,retained=goal+n1)
        save(plan(arm),buf.getvalue())
        print(arm,'changed goal positions',delta,flush=True)
    require(digest(plan('A'))==digest(plan('B')),'indices A/B')
    parents={name(p):digest(p) for home in (before,after)for p in (home/'verified.json',home/'registration.json')}
    save(BASE/'draws/verified.json',dict(bound=parents,positions=digest(plan('A')),change=delta,native=[n0,n1],goals=n))
def mapping(arm):
    require(digest(plan(arm))==read(BASE/'draws/verified.json')['positions'],'draw plan')
    with np.load(plan(arm),allow_pickle=False)as arr:
        a,b=arr['natural'],arr['retained']
    idx={v.tobytes():w for v,w in zip(a,b,strict=True)}
    require(len(idx)==len(a)==16384,'unique draw keys')
    def retained(batch,rng):
        z=PICK(batch,rng)
        require(batch.extra is not None,'A11 only')
        z[48:]=idx[np.asarray(z,dtype='<i8').tobytes()]
        return z
    return retained
def ensure_gate():
    expected=read(guards.proof(gate.BASE))
    require(expected['approved']and expected['ratio']<=.95 and len(expected['trials'])==2,'dense gate')
    for v in expected['trials'].values():
        require(len(v)==6 and [t['captured']for t in v[2:]]==[False,True,True,False] and
                len({(t['log'],t['state'])for t in v[2:]})==1,'gate mismatch')
@contextlib.contextmanager
def dispatch(stage,label,arm=None):
    require((stage,label)in SITES,'unregistered variant')
    groups,online,root=args_for(stage,label)
    with contextlib.ExitStack()as s:
        s.enter_context(guards.install())
        s.enter_context(patch.multiple(tx,TX=groups,now_bank=native,data_files=data_files))
        s.enter_context(patch.multiple(on,TX=groups,ON=online))
        if stage!='online':
            ensure_gate()
            s.enter_context(patch.object(gate.fit.Fitting,'step_once',gate.step))
        if stage=='fixed'and arm is not None:s.enter_context(patch.object(tx.Batch,'pick',mapping(arm)))
        yield root
def register(stage,label,root):
    d=data.verified()
    old=prior(stage,label)
    original=read(old/'registration.json')
    spec=original['spec'];require(digest(old/'registration.json')==read(old/'verified.json')['registration'],'original signature')
    files=[D/v for v in original['source']]
    for p in files:require(digest(p)==original['source'][name(p)],'old inputs')
    files+=[ENTRY,ar.ENTRY,ar.CHANGE,data.MAN,data.ENTRY,PROOF,data.BASE/'registration.json',Path(cutlist112.__file__),
            old/'registration.json',old/'verified.json',Path(tx.__file__),Path(on.__file__)]
    tx.setup()
    require(spec.pop('device')==tx.profile(tx.torch) and spec.pop('archive')==read(A/'seal.json'),'historical settings')
    require(spec['primary'] and spec['label']==label,'original study')
    spec.update(primary=False,study='M-33 change two LLDS-related paths',baseline=digest(old/'registration.json'),
          control=stage,original=original['source'][name(X/'cross112.py')])
    if stage=='online':
        spec['budgets']=[x for x in spec['budgets']if x['budget']<=65536]
        require(spec['budgets'][-1]['budget']==65536 and spec['measure']==[65536],'consumed endpoint')
        spec.update(ancestor=on.pair_input(on.rx_parent(label)))
    else:
        require(spec['banks']['native']==d['reference']and spec['seed']==95002,'before bank')
        base=on.pair_input(tx.w_parent(label))
        if label=='W1':
            require(base['key']==spec['parent'] and base['parts']==spec['state']and base['weights']==spec['weights'],'D25')
        else:require(spec['banks']['goal']==d['goal'],'same goals')
        spec.update(parent=base['key'],weights=base['weights'],state=base['parts'])
        spec['banks']['native']=d['native']
        if stage=='fixed':
            map_indices()
            files+=[BASE/'draws/verified.json']
            spec['intervention']='keep same weighted native draws and old goal positions by update, 8193-24576'
    print(name(root),tx.paired_register(root,spec,files),flush=True)
def verify(stage,label,root):
    spec=read(root/'registration.json')['spec']
    require(not (root/'STOP').exists()and read(root/'verified.json')['registration']==digest(root/'registration.json'),'registration')
    for arm in 'AB':
        require(read(root/arm/'done.json')==read(root/'verified.json'),'terminal')
        for c in spec.get('budgets',[]):
            b=c['budget'];tx.fetch(root,arm,on.tag(spec['name'],b),'groups',b)
        if stage!='online':
            draws=np.concatenate([p[3] for p in offline_tape(root,arm,label)])
            require(draws.shape==(8192 if label=='W1'else 16384,96),'number of updates')
            if stage=='fixed':
                with np.load(plan(arm),allow_pickle=False)as arr:
                    require(np.array_equal(draws[:,:48],arr['natural'][:,:48]) and np.array_equal(draws[:,48:],arr['retained']),'fixed goal alignment')
    print(name(root),'verified',digest(root/'verified.json'),flush=True)
def run(stage,label,arm=None):
    tx.torch.set_num_threads(1)
    with dispatch(stage,label,arm) as root:
        if arm is not None:
            require(arm in ('A','B'),'worker')
            return (on.rx if stage=='online'else tx.fit_arm)(label,arm)
        if not (root/'verified.json').is_file():
            register(stage,label,root)
            guards.PAIR(ENTRY,root,[stage,label])
        verify(stage,label,root)
if __name__=='__main__':
    if sys.argv[1:] == ['all']:
        ar.main('check')
        for stage,label in SITES:run(stage,label)
        ar.main('check')
    else:run(*sys.argv[1:])
