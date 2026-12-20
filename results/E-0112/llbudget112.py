"""M-33 / M-19. Precommit a common schedule and freeze new full parents before matched controls."""
from scope112 import *
import cutlist112
import llimpact112 as impact,llprop112 as f,anchorcopy112 as arch,equal112 as eq
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/llds-transfer-equal'/digest(ENTRY)[:10];EARLY=BASE/'prior.json'
ROOT=BASE/'before';PROOF=ROOT/'manifest.json'
CASES={'R28-base':('W1','old'),'R28-natural':('W1','new'),'R34-base':('A11','old'),'R34-natural':('A11','new'),'R34-locked':('A11','fixed')}
CONTRAST=[['R28-base','R28-natural'],['R34-base','R34-natural'],['R34-base','R34-locked'],['R34-locked','R34-natural']]
def parent(key):
    k,mode=CASES[key];p=X/'cross' if mode=='old'else f.BASE/('fixed'if mode=='fixed'else'offline')
    n=8192 if k=='W1'else 24576
    return (p/k,f.tx.tagfit(k,n),'updates',n)
def config(label):
    src=read(f.prior('online',label)/'registration.json')['spec']
    seq=[v for v in src['budgets']if v['budget']<=65536]
    cfg={k:seq[0][k]for k in ('group','course','origin','selection_file','starts_per_batch','method','seed','learning_rate')}
    require(all(all(row[k]==v for k,v in cfg.items())for row in seq)and all(cfg[k]==v for k,v in dict(group=4,
        starts_per_batch=16,method='grpo',seed=95002,learning_rate=2.5e-5,selection_file='uniform-diagnostic.json').items()),'program')
    return dict(cfg,budget=eq.N)
def prereg():
    layout,r=f.tx.bundle(f.tx.LAYOUT,'A')
    require(f.tx.bundle(f.tx.LAYOUT,'B')[1]==r and eq.N==384,'shared materials')
    specs={k:config(k)for k in ('W1','A11')}
    streams={k:eq.reference(layout,v)for k,v in specs.items()}
    states={}
    for k,c in specs.items():
        q,_=eq.schedule(layout,c)
        actual=[q.next()for _ in range(eq.N)]
        state=eq.learn.qstate(q)
        require(sha(pack(actual))==streams[k]['layout'] and eq.learn.fingerprint(state)==streams[k]['queue']and state['variant']==c['course'],'exact queue')
        states[k]={field:eq.learn.fingerprint(value)for field,value in state.items()}
    delta=[key for key,v in states['W1'].items()if v!=states['A11'][key]]
    require(delta==['variant'] and streams['W1']['layout']==streams['A11']['layout'],'identical issue, distinct declared variants')
    return dict(cases={k:list(v)for k,v in CASES.items()},cuts={k:parent(k)[3]for k in CASES},contrasts=CONTRAST,
        programs=specs,deck=streams,queue_difference=delta,fields=states,layout=r['raw'],method='M-19, all previously seen tasks eligible for replay. 24 complete batches of 16 groups of 4. 768 updates. Independent new Adam. No intermediate reset.',
        outcome='one greedy dev E-0018 trip per map per final policy and replica, report every outcome, no selection',
        scope='diagnostic on controlled cards and updates only, not adaptive command budgets. Does not feed S38 or M1.',
        bound={name(v):digest(v)for v in [ENTRY,f.ENTRY,impact.ENTRY,Path(eq.__file__),f.data.MAN,impact.FORE,f.PROOF,
            Path(cutlist112.__file__),X/'courses112.py',X/'stream112.py',X/'transfer112.py',X/'safeexec112.py',
            X/'layout/verified.json',*[f.prior('online',k)/'registration.json' for k in ('W1','A11')]]})
def files():
    require(prereg()==read(EARLY),'protocol')
    verified=impact.BASE/'verified.json';report=read(verified)
    require(report['registration']==digest(impact.BASE/'registration.json'),'matched control')
    paths={ENTRY,EARLY,Path(arch.__file__),verified,impact.BASE/'registration.json',X/'llequal112.py',f.data.MAN,PROOF.parent.parent/'prior.json'}
    for k,v in report['proofs'].items():
        p=impact.BASE/(k+'.json');require(digest(p)==v,'matched results')
        paths.add(p)
    paths.update(D/k for k in read(EARLY)['bound'])
    result={}
    for key in CASES:
        root,tag,u,n=parent(key);config=read(root/'registration.json')
        require(read(root/'verified.json')['registration']==digest(root/'registration.json'),'bound root')
        for q,h in config['source'].items():
            f0=D/q;require(permitted(f0)and not cutlist112.forbidden(f0)and digest(f0)==h,'registration')
            paths.add(f0)
        paths.add(root/'verified.json')
        for a in 'AB':
            paths.update(f.tx.layout_files(a));paths.update(f.tx.parent_files(root,a,tag))
            paths.update([root/a/'done.json',root/a/'read-set.json',root/a/tag/'score.json',root/a/tag/'dev.json'])
            for k,info in config['spec']['banks'].items():
                origin=f.tx.PACKED if k=='goal' or CASES[key][1]=='old' else f.data.BASE/'bank'
                require(info['file']==digest(origin/a/k/'bank.json'),'bank')
                paths.update(f.tx.fileset(origin/a,k))
            if key=='R34-locked':paths.update([f.plan(a),f.BASE/'draws/verified.json'])
            m,s,t,detail=f.tx.fetch(root,a,tag,u,n)
            f.tx.verify_off(s)
            record=dict(receipt=f.tx.receipt(m),contract=m['identity'],state=f.tx.fingerprint(s),end=m['end'])
            require(result.setdefault(key,record)==record and m['end']['updates']==n,'original pair')
    return sorted(paths),result
def archive(mode):
    f.tx.torch.set_num_threads(1)
    if mode=='plan':
        print(name(BASE),save(EARLY,prereg()),read(EARLY)['deck'])
        return
    f.ar.main('check')
    with patch.multiple(arch,BASE=ROOT,files=files,HERE=ENTRY):arch.check(mode)
if __name__=='__main__':archive(sys.argv[1])
