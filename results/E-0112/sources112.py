"""First 84 candidate streams + D25 and early siblings with the same registered schedules."""
from materials112 import *
import fastfit112
FAM='grpo-g4-grpo-s95002-family-fixed'
D25='grpo-g4-grpo-s95002-retry-16-groups'
GRAD='grpo-g4-grpo-s95002-retry-group-gradient'
SPECIAL=[D25,FAM+'-r2',FAM,GRAD,'grpo-g4-grpo-s95002-family-frontier']
HEAD=X/'head'
FIRST=X/'first'
SIB=X/'siblings'
def phase(k):return {HEAD:'head',FIRST:'first',SIB:'siblings'}[k]
def grouping(j):
    early=[a for a,r in j.items() if r['early']]
    other=[a for a,r in j.items() if not r['early'] and (a.endswith(('retry-anchor-005','retry-anchor-020','retry-16-groups'))) and a!=D25]
    batches={HEAD:SPECIAL,FIRST:sorted(set(early)-set(SPECIAL),key=lambda a:(0 if 'retry-' in a else 1 if '-sarsa-' in a else 2 if '-grpo-s' in a else 3,a)),SIB:other}
    require(len(early)==84 and len(set(a for rows in batches.values() for a in rows))==88,'partition')
    return batches
def tag(a,n):return a+'-'+str(n)
def verified_end(folder,arm,a,n):
    return fetch(folder,arm,tag(a,n),'groups',n)
def inputs(folder,arm):
    items=layout_files(arm)+parent_files(X/'early',arm,'B12')+raw_inputs()
    if folder==FIRST:items+=parent_files(X/'early',arm,'Lambda6')+parent_files(HEAD,arm,tag(FAM+'-r2',131072))
    if folder!=HEAD:items+=layout_files(arm,LABELS)
    return items
def payload(folder,arm):
    maps,d=bundle(LAYOUT,arm)
    b,st=early_source(arm)
    donors={'grpo':(b,st['net'])}
    if folder==FIRST:
        m,state,_,_=verified_end(HEAD,arm,FAM+'-r2',131072)
        donors['distance24']=m['semantic'],state['net']
        sar,v=early_source(arm,'Lambda6')
        donors['sarsa']=sar,v['net']
    if folder!=HEAD:
        labels,r=bundle(LABELS,arm)
        require(r['detail']['teacher']==b and list(labels)==[t for k,t in maps['retry']],'candidate transfer')
    else:labels=None
    detail=dict(layout=d['raw'],parents={k:[a,initial_weights(w)] for k,(a,w) in donors.items()},cohort=sha(pack(labels)))
    return maps,donors,labels,detail
def selected(folder):
    j=read(X/'resolved.json')['registrations']
    titles=grouping(j)[folder]
    return titles,{a:blocks(j[a]) for a in titles}
def register(folder):
    setup()
    titles,configs=selected(folder)
    a,b=[payload(folder,s)[-1] for s in ('A','B')];require(a==b,'different verified inputs')
    evidence=[X/'checks/speed'/digest(X/n)[:10]/'confirmed.json' for n in ('fast112.py','fastfit112.py')]
    proof=read(evidence[-1]);require(proof['matched'],'speed preflight')
    data=[*RETRY_CODE,X/'materials112.py',X/'fastfit112.py',Path(__file__),X/'resolved.json',*evidence,*raw_inputs()]
    spec=dict(order=titles,programs=configs,basis=a,stage=phase(folder),choice='historical branch names, full groups at recorded cutoffs, no stopping/selection by dev',
              dev=[tag(D25,131072)] if folder==HEAD else [],inputs='A to A, B to B. Own regenerated B12, plans and training maps. Weights only, new Adam.',
              selection='online recomputation with own train-720, saved calibration and failed candidates, historical frontier level and size held fixed',
              fixed='original temperature, 2 epochs, width, starts, optimizer LR and seed by registration',
              speed='no RNG capture; all numerical tests required; complete 48-sample ordinary GRPO only for graph backward')
    print(phase(folder),len(titles),paired_register(folder,spec,data),flush=True)
def configure(cfg,maps,labels):
    if version(cfg)=='leader-transfer':
        base=maps['base']
        return Schedule(base,cfg['seed']),rows_of(base)
    return schedule(cfg,maps['base'],maps['family'],maps['retry'],maps['extra'],labels)
def actual_selector(cfg):
    name_=cfg.get('selection_file')
    return name_ and name_!='uniform-diagnostic.json'
def fast(l,cfg):
    if (cfg['method']=='grpo' and loss_for(cfg)==objectives.fit and version(cfg) not in BETAS and
        'temperature' not in cfg and 'temperature_after_bump' not in cfg):return fastfit112.Mini(l)
def choices(folder,arm,title,cfg,labels,rows,tape,prior):
    if not actual_selector(cfg):return
    require(labels is not None,'labels required')
    d=selections(labels,rows,[json.loads(line) for line in tape.splitlines()],prior)
    save(folder/arm/'selection'/f"{title}-{cfg['budget']}.json",d)
    return d
def execute(folder,arm,reg,plan,maps,donors,labels,a):
    configs=plan['programs'][a];cfg=configs[0]
    parent,w=donors[cfg['origin']] if cfg['origin']!='scratch' else ('RANDOM-'+str(cfg['seed']),None)
    q,rows=configure(cfg,maps,labels)
    l=new_learner(w,cfg);h={};tape=b'';prior=None
    getter=collector(l,cfg)
    fit=fast(l,cfg) or fitter(cfg,w)
    before=initial_weights(l.net.state_dict())
    require(w is None or before==initial_weights(w),'initial weights')
    print(utc(),arm,a,'begin',before[:12],flush=True)
    stats=[]
    for i,c in enumerate(configs):
        require((cfg['origin'],cfg['group'],cfg['method'],cfg['seed'],version(cfg))==(c['origin'],c['group'],c['method'],c['seed'],version(c)),'unexpected change')
        sel=choices(folder,arm,a,c,labels,rows,tape,prior)
        choose(q,c,sel)
        tag_=tag(a,c['budget'])
        parent,tape,h=block(folder,arm,a,c,reg,parent,l,q,h,rows,tape,
            options=dict(selection=sha(pack(sel)),initial=before,fit=type(fit).__name__,origin=cfg['origin']),
            fit=fit,collect=getter,calibrate=temperature)
        if actual_selector(c) and i+1<len(configs):
            prior=assess_train(l.net,rows,maps['retry'])
            decision=save(folder/arm/'calibration'/(tag_+'.z'),zlib.compress(pack(prior),3))
            wait_peer(folder,arm,tag_+'-screen',dict(actions=decision))
        if tag_ in plan['dev']:
            with torch.random.fork_rng(devices=[0]):
                result=action_dev(l.net,folder/arm/tag_);l.net.train()
            wait_peer(folder,arm,tag_+'-dev',result)
            print(utc(),arm,'D25',result,flush=True)
        stats.append(dict(stage=tag_,key=parent,commands=l.commands,updates=l.updates,groups=q.i))
    save(folder/arm/'reports'/(a+'.json'),stats)
    return stats
def work(folder,arm):
    setup();reg,plan=registered_spec(folder)
    tags=[tag(a,c['budget'])+post for a,v in plan['programs'].items() for c in v for post in ('','-screen','-dev')]
    opened=own_input(folder,arm,[*inputs(folder,arm),*peer_inputs(folder,tags)])
    maps,donors,labels,d=payload(folder,arm);require(d==plan['basis'],'changed basis')
    custom_recent();out={}
    for a in plan['order']:
        require(not (folder/'STOP').exists(),'peer')
        out[a]=execute(folder,arm,reg,plan,maps,donors,labels,a)
        save(folder/arm/'reads'/(a+'.json'),sorted(opened))
    save(folder/arm/'done.json',dict(registration=reg,outputs=out,commands=sum(e[-1]['commands'] for e in out.values()),updates=sum(e[-1]['updates'] for e in out.values())))
def preflight():
    setup()
    ids=read(X/'checks/training-ids.json')['retry']
    base=read(F/'train-pools.json');fam=read(F/'family-frontier/train.json')
    extra={k:read(F/k/'train.json') for k in ['obstacle-bridge','service-bridge']}
    extra['linked']=read(F/'linked-course/tasks.json')
    extra['rotations']=read(F/'direction-course/train.json');extra['rotation-index']=read(F/'direction-course/index.json')
    labels=read(F/'greedy-retry/candidates.json')['labels']
    maps=dict(base=base,family=fam,retry=ids,extra=extra)
    report={};custom_recent()
    for folder in (HEAD,FIRST,SIB):
        titles,programs=selected(folder)
        for a in titles:
            cfg=programs[a][0];q,rows=configure(cfg,maps,labels)
            sel=selections(labels,rows,[],None) if actual_selector(cfg) else None
            if sel is not None:
                saved=read(F/'greedy-retry/decisions'/cfg['selection_file'])
                require(sel['eligible']==saved['eligible'],a+' selection')
            choose(q,cfg,sel)
            tested=0;limit=0
            with (F/'runs'/a/'groups.jsonl').open('rb') as f:
                for line in f:
                    if limit>=cfg['budget']:break
                    g=json.loads(line);tid,kind=q.next()
                    require((g['task'],g['kind'])==(tid,kind) and rows[tid]['name']==g['rides'][0]['name'],(a,tested,kind,g['kind'],rows[tid]['name'],g['rides'][0]['name']))
                    if hasattr(q,'observe_group'):q.observe_group(kind,g['wins'],cfg['group'])
                    if g['wins']!=cfg['group']:q.weak.add(tid)
                    tested+=1;limit=g['commands']
            report[a]=dict(checked=tested,actual=limit,sha=fingerprint(qstate(q)))
    save(X/'checks'/('first-'+digest(Path(__file__))[:10]+'.json'),report)
    print('preflight',len(report),sum(d['checked'] for d in report.values()))
if __name__=='__main__':
    if sys.argv[1]=='check':preflight()
    elif sys.argv[1]=='ppo':run_pair(X/'ppo112.py',X/'ppo',[])
    else:
        folder={'head':HEAD,'first':FIRST,'siblings':SIB}[sys.argv[1]]
        if sys.argv[2]=='run':register(folder);run_pair(Path(__file__),folder,[sys.argv[1]])
        else:work(folder,sys.argv[2])
