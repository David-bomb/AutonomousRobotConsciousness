"""M-52. Inspect the complete early transfer scheme. Never call a training or evaluation function."""
from scope112 import *
import cutlist112
import seedload112 as base
import copy
s=base.src
ENTRY=Path(__file__)
BASE=X/'checks/early-clocks'/digest(ENTRY)[:10]
TAGS=[k for k in s.STAGES if k not in ('B00','elect')]
def state(root,arm,k):
    require(k in TAGS and arm in ('A','B') and (root==s.ROOT or
       (arm=='A'and root in [X/'checks/dispersion/fcd9cbfbda/roots'/n for n in ('96101','96102')])),'scope')
    d=root/arm/k;c=read(d/'contract.json');sync=root/'sync'/arm/(k+'.json')
    receipt=read(sync)
    require(c['registration']==digest(root/'registration.json')and c['branch']==k,'registration')
    files=[f for f in d.glob('gen-*')if(f/'COMMIT').is_file()]
    require(len(files)==1,'ambiguous generation')
    folder=files[0];r=folder/'receipt.json'
    require(folder.resolve()==folder and (folder/'COMMIT').read_text('ascii')==digest(r),'commit')
    doc=read(r)
    require(receipt==dict(key=doc['semantic'],weights=doc['weights'],parts=doc['parts'],tape=doc['tape'],extra=doc['extra'])
            and doc['identity']==c and digest(folder/'state.pt')==doc['state'],'signed payload')
    # load_one also checks the tape, the complete state, all part hashes and the semantic binding.
    sig,st,_,_=s.load(d,c)
    require(sig==doc,'reloaded different generation')
    return st,dict(root=name(d),registration=c['registration'],receipt=digest(r),sync=digest(sync),
             semantic=doc['semantic'],payload=doc['state'],parent=c['parent'],initial=c['start']['updates'],
             updates=doc['end']['updates'],adam=doc['parts']['adam'],network=doc['weights'])
def report(st):
    data=st['adam'];mom=data['state']
    return dict(updates=st['counters']['updates'],groups=[list(g['params']) for g in data['param_groups']],
        keys=sorted(mom),clock={str(i):float(v['step'].item())for i,v in mom.items()},
        formats=sorted(set(str(v['step'].dtype)for v in mom.values())),
        sizes={str(i):list(v['exp_avg'].shape)for i,v in mom.items()})
def series(root,arm):
    previous={};results={}
    picked=read(root/arm/'teacher.json')['chosen']
    require(picked in ('normal','low')and len(TAGS)==40,'source')
    for j,k in enumerate(TAGS):
        st,rec=state(root,arm,k);prior=TAGS[j-1] if j else None
        if k in ('low1','normal1'):prior='Lambda6'
        elif k=='adapt1':prior=picked+'5'
        elif k=='B01':prior=None
        h=previous[prior]['semantic'] if prior else ('RANDOM' if k=='S1'else digest(root/arm/'B00.json'))
        reset=k in ('S1','low1','normal1','B01')
        require(rec['parent']==h and rec['initial']==(0 if reset else previous[prior]['updates']),'ancestry '+k)
        previous[k]=rec
        results[k]=dict(components=rec,observation=report(st),parent=prior,reset=reset)
    return dict(seed=read(root/'registration.json')['seed'],selection=picked,records=results)
def inventory(mode):
    s.torch.set_num_threads(1)
    if mode=='original':
        subjects={arm:series(s.ROOT,arm)for arm in 'AB'}
        require(subjects['A']['selection']==subjects['B']['selection'] and
            all(subjects['A']['records'][k]['observation']==subjects['B']['records'][k]['observation'] and
               subjects['A']['records'][k]['components']['semantic']==subjects['B']['records'][k]['components']['semantic']
               for k in TAGS),'paired clocks')
    else:
        require(mode=='roots','case')
        subjects={n:series(X/'checks/dispersion/fcd9cbfbda/roots'/n,'A')for n in ('96101','96102')}
        require(all(subjects[n]['seed']==int(n) for n in subjects),'wrong seed')
    missing=[];delta=[];types=set()
    for arm,a in subjects.items():
        for k,r in a['records'].items():
            v=r['observation'];types.update(v['formats'])
            if v['groups']!=[list(range(10))]or v['keys']!=list(range(10)):missing.append([arm,k])
            if set(v['clock'].values())!={v['updates']}:delta.append([arm,k,sorted(set(v['clock'].values())),v['updates']])
    out=dict(source=digest(ENTRY),cohort=mode,subjects=subjects,formats=sorted(types),missing=missing,different=delta)
    print(name(BASE),save(BASE/(mode+'.json'),out),mode,2*len(TAGS),missing,delta[:6],sorted(types),flush=True)
def actor(k):
    s.setup()
    return s.model('sarsa',trace=True)if k=='U80'else s.model('grpo')
def broken(st,which):
    x=copy.deepcopy(st)
    v=x['adam']['state']
    if which=='missing':del v[0]
    elif which=='empty':v.clear()
    elif which=='fraction':v[0]['step'].fill_(.5)
    elif which=='stale':v[0]['step'].sub_(1)
    else:raise ValueError('unknown fault')
    return x
def probe():
    ledger=read(BASE/'original.json')
    require(ledger['source']==digest(ENTRY) and not ledger['missing'] and not ledger['different'],'read real clocks first')
    s.setup();seen={}
    for k in ('U80','low5'):
        st,rec=state(s.ROOT,'A',k)
        require(ledger['subjects']['A']['records'][k]['components']==rec,'previous state')
        start=s.fingerprint(st)
        cases={}
        for label in ('original','empty','missing','fraction','stale'):
            x=copy.deepcopy(st) if label=='original'else broken(st,label)
            given=s.fingerprint(x);instance=actor(k);before=s.fingerprint(s.capture(instance))
            with base.install():
                require(s.apply is base.checked,'active guard')
                try:s.apply(instance,x)
                except (ValueError,TypeError,RuntimeError,KeyError)as exc:failure=type(exc).__name__+' '+str(exc)
                else:failure=None
            require(s.fingerprint(x)==given and s.fingerprint(st)==start,'mutated source')
            actual=s.capture(instance)
            if failure is None:
                require(s.fingerprint(actual['adam'])==s.fingerprint(x['adam']),'different imported optimizer')
            cases[label]=dict(rejection=failure,changed=before!=s.fingerprint(actual),n=len(actual['adam']['state']),
                         steps=sorted({float(t['step'].item())for t in actual['adam']['state'].values()}))
        require(cases['original']['rejection']is None,'failed positive control')
        seen[k]=cases
    record=dict(code=digest(ENTRY),evidence=digest(BASE/'original.json'),original_guard=digest(base.ENTRY),cases=seen,
        limit='Controlled mutation after a complete read. No historical mutation, training, forward pass or optimizer step.')
    print(name(BASE),save(BASE/'old.json',record),{k:[n for n,t in v.items()if t['rejection']is None]for k,v in seen.items()})
if __name__=='__main__':
    mode,=sys.argv[1:]
    if mode=='probe':probe()
    else:inventory(mode)
