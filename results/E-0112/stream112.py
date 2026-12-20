"""Training streams for E-0112. Runtime may read only newly built data or train maps."""
from bridge112 import *
import reserve_objectives as reservoir
from protocol import Schedule
NS=basic()
NS.update(BANDS=frontier.BANDS,Schedule=Schedule)
registered('frontier.py','FamilySchedule',NS)
registered('group_update.py','fit_group',NS)
registered('night.py','training_temperature',NS)
registered('retry_candidates.py','rides',NS)
SOURCE_CODE=CORE+hash_code('stream')+[F/(s+'.py') for s in ['objectives','reserve_objectives','protocol','frontier_data']]+[(V/f if (V/f).is_file() else F/f) for f in ('night.py','retry_course.py','pooled_groups.py','group_update.py','frontier.py','retry_candidates.py')]
def seed_policy(weights,seed,lr=.0001):
    setup()
    if weights is None and seed!=95002:
        l=model('grpo',lr)
        torch.manual_seed(seed)
        l.net=type(l.net)().cuda()
        l.optim=torch.optim.Adam(l.net.parameters(),lr=lr)
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        l.rng.seed(seed+1)
    else:l=initialize(weights,seed,lr)
    require(not l.optim.state and l.updates==l.commands==0,'nonempty initial state')
    return l
def full(l,q,h):
    s=capture(l);s['counters']['groups']=q.i
    s.update(queue=tensor_tree(qstate(q)),history=tensor_tree(h))
    return s
def install(l,q,st):
    copy1=st.copy()
    copy1['counters']={k:v for k,v in st['counters'].items() if k!='groups'}
    require(st['counters']['groups']==st['queue']['i'],'queue mismatch')
    apply(l,copy1)
    # q constructed with the exact class/pool before loading. No pickle of its implementation.
    for k,obj in st['queue'].items():
        if k=='weak':q.weak=set(obj)
        elif k=='rng':
            require(q.rng.keys()==obj.keys(),'rng fields')
            for key,g in obj.items():q.rng[key].setstate(g)
        elif isinstance(getattr(q,k,None),random.Random):getattr(q,k).setstate(obj)
        else:setattr(q,k,copy.deepcopy(obj))
    h=copy.deepcopy(st['history'])
    require(fingerprint(full(l,q,h))==fingerprint(st),'continuation changed')
    return h
def rows_of(pools):
    rows={r['task_id']:r for data in pools.values() for r in data}
    require(rows and all('train' in r['name'] for r in rows.values()),'only train')
    return rows
def version(t):return t['course'] if 'course' in t else ''
def retry_class(ids):
    # A data-only version of the registered class, no reads of legacy candidates.
    qns=dict(Schedule=Schedule,random=random,defaultdict=defaultdict,OUT=Path('unused'),
        read=lambda _:dict(labels=dict.fromkeys(ids)),digest=lambda p:None)
    registered('retry_course.py','RetrySchedule',qns)
    return qns['RetrySchedule']
def set_retry(q,cfg,eligible):
    # Preserve the historical decision reset even when two eligible lists happen to be equal.
    dec=sha(pack([cfg['budget'],cfg['seed'],eligible])) if version(cfg) in ('retry-uniform','retry-greedy') else 'uniform-diagnostic'
    if q.decision==dec:return
    q.choices['targeted']=q.by_family(eligible)
    q.variant=version(cfg);q.decision=dec
    q.decks={k:v for k,v in q.decks.items() if k[0]!='targeted'}
    q.family_decks.pop('targeted',None)
def standard(cfg,basic_pools,family,ids):
    kind=version(cfg);seed=cfg['seed'];base=basic_pools.copy()
    if kind in ('family-frontier','family-fixed'):
        base.update(family);q=NS['FamilySchedule'](base,seed)
    elif kind.startswith('retry-'):
        base.update(family);q=retry_class(ids)(base,seed)
    elif kind in ('','eight-starts','temperature-050'):q=Schedule(base,seed)
    else:raise ValueError('unregistered '+kind)
    return q,base
def begin(q,cfg,eligible=()):
    if version(cfg).startswith('retry-'):set_retry(q,cfg,list(eligible))
    elif hasattr(q,'begin_block'):q.begin_block(cfg)
def loss_for(cfg):
    name_=version(cfg)
    if name_=='retry-group-gradient':return NS['fit_group']
    if name_=='retry-16-groups':return NS['fit_pooled']
    return objectives.fit
def key_of(t):return t['semantic']
def blocks(r):return [item[-1] for item in r['contracts']]
def first_updates(l,probe):
    """Observe first post-clipping gradient and moment state without changing the optimization."""
    def before(opt,args,kwargs):
        if not probe:
            probe.update(before=net_digest(l.net),gradient=fingerprint({k:p.grad for k,p in l.net.named_parameters()}))
    def after(opt,args,kwargs):
        if 'moments' not in probe:probe.update(after=net_digest(l.net),moments=fingerprint(opt.state_dict()))
    return l.optim.register_step_pre_hook(before),l.optim.register_step_post_hook(after)
def sample_groups(l,q,h,cfg,rows,*,collect=None,fit=None,halt=None,limit=None,verbose=False):
    """Match the historical complete-group cutoff, discard nothing, flush last partial minibatch."""
    method=cfg['method'];group=cfg['group'];n=cfg.get('starts_per_batch',1);threshold=cfg['budget']
    require(n==1 or method=='grpo','group semantics')
    train=[];pending=[];adv=[];proof={}
    fit=fit or loss_for(cfg);collect=collect or NS['collect']
    hooks=first_updates(l,proof)
    start=time.monotonic();start_commands=l.commands
    while (l.commands<threshold if limit is None else q.i<limit):
        require_strict(torch)
        if halt is not None and (len(train)%64==0):require(not halt.exists(),'peer failure')
        tid,kind=q.next()
        paths,records=collect(l,rows[tid],group)
        values=[r['actual_return'] for r in records];wins=sum(r['success'] for r in records)
        if hasattr(q,'observe_group'):q.observe_group(kind,wins,len(records))
        if wins!=group:q.weak.add(tid)
        l.commands+=sum(map(len,paths));yes=objectives.accepted(method,records)
        a=[];stats=[];prev=l.updates
        if yes:
            a=reservoir.adapted_advantages(method,records) if method in reservoir.METHODS else objectives.advantages(values,method,tid,h)
            pending.extend(paths);adv.extend(a)
        end=l.commands>=threshold if limit is None else q.i>=limit
        if pending and (len(pending)>=n*group or end):
            stats=fit(l,pending,adv,'grpo' if method in reservoir.METHODS else method)
            pending.clear();adv.clear()
            for hook in hooks:hook.remove()
            hooks=()
        require(l.updates-prev==len(stats),'update accounting')
        train.append(dict(group=q.i,task=tid,kind=kind,wins=wins,varying=min(values)!=max(values),
            accepted=yes,commands=l.commands,updates=l.updates,mean_loss=sum(s[0] for s in stats)/len(stats) if stats else None,
            clip_fraction=sum(s[1] for s in stats)/len(stats) if stats else None,max_grad=max((s[2] for s in stats),default=0.),
            adv=a,applied=len(stats),pending=len(pending),norms=[s[2] for s in stats],rides=records))
        if verbose and len(train)%128==0:
            print(utc(),'group',q.i,l.commands,l.updates,'commands/s',round((l.commands-start_commands)/(time.monotonic()-start)),flush=True)
    require(not pending and not adv,'unfinished updates')
    for hook in hooks:hook.remove()
    return train,proof
def stats_of(train):
    return dict(groups=len(train),commands=sum(r['steps'] for t in train for r in t['rides']),
        wins=sum(t['wins'] for t in train),accepted=sum(t['accepted'] for t in train),
        varying=sum(t['varying'] for t in train),updates=sum(t['applied'] for t in train),
        nonzero_updates=sum(g!=0 for t in train for g in t['norms']),nonzero_advantages=sum(a!=0 for t in train for a in t['adv']),
        tasks=len({t['task'] for t in train}),kinds=dict(Counter(t['kind'] for t in train)))
def block(root,arm,title,cfg,reg,parent,l,q,h,rows,tape,*,options=None,fit=None,collect=None,calibrate=None,expected=None):
    tag=title+'-'+str(cfg['budget'])
    folder=root/arm/tag
    t=dict(registration=reg,branch=tag,parent=parent,seed=cfg['seed'],budget=cfg['budget'],unit='groups',codec='zlib',width=cfg['group'],
           before=fingerprint(full(l,q,h)),tasks=sha(pack(rows)),prefix=sha(tape),config=cfg,options=options or {})
    save(folder/'contract.json',t)
    prev=obtain(folder,t,False)
    if prev is None:
        start=time.monotonic()
        cal=calibrate(l,cfg) if calibrate else NS['training_temperature'](l.net,cfg.get('temperature',.25))
        try:train,proof=sample_groups(l,q,h,cfg,rows,fit=fit,collect=collect,halt=root/'STOP',verbose=True)
        finally:
            if cal:cal.remove()
        more=tape_text(train);out=commit(folder,t,full(l,q,h),tape+more,dict(probe=proof,stats=stats_of(train)))
        print(utc(),arm,tag,out[0]['end'],out[0]['weights'][:12],round(time.monotonic()-start,1),'sec',flush=True)
    else:out=prev
    m,st,tape2,detail=out
    require(tape2.startswith(tape),'earlier tape changed')
    wait_peer(root,arm,tag,receipt(m))
    if expected is not None:require(m['weights']==expected,'check step')
    if prev is not None:h=install(l,q,st)
    require(fingerprint(full(l,q,h))==fingerprint(st),'state live after commit')
    return m['semantic'],tape2,h
def new_learner(weights,cfg,rate=None):
    return seed_policy(weights,cfg['seed'],rate or cfg.get('learning_rate',.0001))
