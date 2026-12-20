"""M-33 / M-19. Same 384 group slots. No policy selection and no downstream edges."""
from scope112 import *
import cutlist112
import llbudget112 as store,llimpact112 as compare,llprop112 as f,equal112 as eq,stream112 as learn
import transfer112 as t,safeexec112 as guards
ENTRY=Path(__file__);BASE=store.BASE;TOKEN='common-384'
def protocol():
    require(digest(store.EARLY)=='cfd20402acdb2b607219134fdfa3f867a2a324b50e681a240fb3f124e4fc18da','frozen schedule')
    spec=read(store.EARLY)
    for k,h in spec['bound'].items():require(digest(D/k)==h,k)
    return spec
def register(key):
    plan=protocol();label=store.CASES[key][0]
    parent=store.parent(key);receipt=t.pair_input(parent)
    require(read(store.PROOF)['experiments'][key]['receipt']==receipt,'prior state')
    spec=dict(primary=False,study='M-33 diagnostic',label=key,actor=receipt,source_cut=parent[3],expected=plan['deck'][label],
              recipe=plan['programs'][label],limit=eq.N,updates=eq.N*2,layout=plan['layout'],method=plan['method'],score=plan['outcome'])
    files=[ENTRY,store.ENTRY,store.EARLY,store.PROOF,Path(cutlist112.__file__),Path(t.__file__),Path(learn.__file__),
           Path(eq.__file__),Path(eq.decks.__file__),f.ENTRY,compare.ENTRY,*t.ACTIVE_CODE,*t.raw_inputs(),X/'resolved.json']
    print(key,t.paired_register(BASE/key,spec,files),flush=True)
def run(key,arm):
    protocol();t.setup()
    folder=BASE/key;reg,s=t.registered_spec(folder);src=store.parent(key);cfg=s['recipe']
    tags=[TOKEN,TOKEN+'-dev']
    opened=t.own_input(folder,arm,[*t.raw_inputs(),*t.packed_parent(src,arm),*t.layout_files(arm),*t.peer_inputs(folder,tags)])
    m,st=t.source_receipt(src,arm)[:2]
    require(t.receipt(m)==s['actor']and m['end']['updates']==s['source_cut']==src[3],'start')
    maps,v=t.bundle(t.LAYOUT,arm);require(v['raw']==s['layout']and eq.reference(maps,cfg)==s['expected'],'fixed deck')
    q,rows=eq.schedule(maps,cfg)
    model=t.new_learner(st['net'],cfg)
    require(not model.optim.state and learn.net_digest(model.net)==m['weights'],'fresh transfer')
    h={};prior=learn.fingerprint(learn.full(model,q,h))
    contract=dict(registration=reg,branch=TOKEN,parent=m['semantic'],unit='groups',seed=cfg['seed'],fixed_groups=eq.N,
        observed_only=True,width=4,codec='zlib',config=cfg,before=prior,tasks=sha(pack(rows)))
    path=folder/arm/TOKEN;sample=path/'contract.json'
    if sample.exists():
        r=read(sample)
        require({k:v for k,v in r.items()if k!='budget'}==contract,'resume identity')
        got=t.obtain(path,r,False)
    else:got=None
    if got is None:
        groups,probe=learn.sample_groups(model,q,h,cfg,rows,collect=t.fast112.Forward(model),fit=t.NS['fit_pooled'],
            halt=folder/'STOP',limit=s['limit'],verbose=True)
        require([g['applied']for g in groups]==([0]*15+[32])*24,'optimizer batches')
        require(sha(pack([(g['task'],g['kind'])for g in groups]))==s['expected']['layout'],'card order')
        state=learn.full(model,q,h)
        require(q.i==eq.N and model.updates==s['updates'] and learn.fingerprint(state['queue'])==s['expected']['queue'],'end')
        require(model.commands==sum(len(v['commands'])for g in groups for v in g['rides']),'commands')
        identity=dict(contract,budget=model.commands)
        save(sample,identity)
        a=t.commit(path,identity,state,t.tape_text(groups),dict(probe=probe,measured=learn.stats_of(groups)))[0]
    else:
        a,state=got[:2];h=learn.install(model,q,state)
        require(learn.fingerprint(learn.full(model,q,h))==learn.fingerprint(state),'rollback')
    t.wait_peer(folder,arm,TOKEN,t.receipt(a))
    dev=t.assess(folder,arm,TOKEN,model)
    require(learn.fingerprint(learn.full(model,q,h))==learn.fingerprint(state)and a['weights']==dev['weights'],'evaluation')
    save(folder/arm/'read-set.json',sorted(opened))
    save(folder/arm/'done.json',dict(registration=reg,stored=t.receipt(a),dev=dev,parent=m['semantic'],actual=a['end'],scope='384 groups only'))
def readback(key):
    root=BASE/key;cfg=read(root/'registration.json')['spec'];ok=read(root/'verified.json')
    require(ok['registration']==digest(root/'registration.json') and cfg['actor']==t.pair_input(store.parent(key)),'input')
    a=ok['actual'];n=a['commands']
    m,s,tape,info=t.fetch(root,'A',TOKEN,'groups',n);z,b,two,extra=t.fetch(root,'B',TOKEN,'groups',n)
    require(t.receipt(m)==t.receipt(z)==ok['stored']and t.fingerprint(s)==t.fingerprint(b)and tape==two and extra==info,'pair')
    rows=[json.loads(line) for line in tape.splitlines()]
    require(len(rows)==a['groups']==384 and a['updates']==768 and not rows[-1]['pending'] and
        sum(len(r['commands'])for g in rows for r in g['rides'])==n and len(rows)*4==sum(len(r['rides'])for r in rows)and
        [r['applied']for r in rows]==([0]*15+[32])*24 and sha(pack([(g['task'],g['kind'])for g in rows]))==cfg['expected']['layout'] and
        cfg['expected']['queue']==t.fingerprint(s['queue']),'matched volume')
    dev,score=compare.outcome(root,TOKEN,m['weights'])
    require(score==ok['dev'],'evaluation binding')
    return dict(dev=dev,score=score,proof=ok['stored'],end=a,source=cfg['actor'],wins=sum(g['wins']for g in rows)),rows
def examine():
    out={};records={};effects={}
    for key in store.CASES:
        out[key],records[key]=readback(key)
        print(key,out[key]['score']['wins'],out[key]['end']['commands'],flush=True)
    for a,b in store.CONTRAST:
        d=compare.pairs({'384':out[a]},{'384':out[b]})['384']
        d['first']=compare.firstchange(records[a],records[b],['rides','mean_loss','norms','task','kind','commands'])
        require(d['first']['task']==d['first']['kind']==None,'schedules')
        effects[a+'--'+b]=d
    return dict(plan=digest(store.EARLY),archive=digest(store.PROOF),code=digest(ENTRY),stages=compare.without_dev(out),effects=effects)
def all_jobs():
    store.archive('check')
    with guards.install():
        for key in store.CASES:register(key)
        for key in store.CASES:
            if not (BASE/key/'verified.json').is_file():guards.PAIR(ENTRY,BASE/key,[key])
            readback(key)
    report=examine();store.archive('check')
    print(name(BASE),save(BASE/'verified.json',report))
if __name__=='__main__':
    if sys.argv[1:]==['run']:all_jobs()
    else:
        require(sys.argv[1]in store.CASES and sys.argv[2]in ('A','B'),'worker')
        with guards.install():run(*sys.argv[1:])
