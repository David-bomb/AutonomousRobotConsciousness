"""Other *consumed* providers. Templates never load an old actor inside a primary worker."""
from apprentice112 import *
import dataclasses,contextvars
FEED=X/'supply'
FRESH=X/'suffix-eligibility'
SHIFT=65550
FRONT='leader-native-frontier'
FLAT='leader-native-uniform'
SUFFIX=('native-no-prefix','native-reverse-prefix')
PARENT25=verified_transfer(HEAD,D25,131072)
F_CODE=STUDENT_CODE+[Path(__file__),*[F/(n+'.py') for n in ('native_suffix_probe','native_suffix_course','leader_family',
                        'achieved34_rollout_pool','achieved_continuation','archive_achieved_peak','pooled_transfer','leader_frontier')]]
def classes():
    j=read(X/'resolved.json')['registrations']
    covered={a for lst in grouping(j).values() for a in lst}|{R28,R34,*ONLINE_KEYS.values()}
    other={a:blocks(t) for a,t in j.items() if a not in covered}
    require(len(covered)==93 and len(other)==68,'provider census')
    return other
def outlet_kind(c):
    k=c['course']
    if k in (FRONT,FLAT):return 'leaders'
    if k.startswith('native-rollout-') and k.endswith('-starts'):return 'rollouts'
    if k.startswith('peak-rate-'):return 'peak'
    if k in SUFFIX:return 'suffix'
    if k.startswith('pooled-lr'):return 'rates'
def series(kind):
    chosen={k:rows for k,rows in classes().items() if outlet_kind(rows[0])==kind}
    require(kind and chosen,kind)
    return chosen
def make_labelling(stage,book,labels):
    tasks=book['family']['native']
    require(set(labels)=={r['task_id'] for r in tasks},'960 training ids')
    use=[lab['family'] for lab in labels.values() if lab['kind']=='recoverable']
    return dict(labels=labels,policy=stage,recoverable=len(use),families=len(set(use)),eligible=len(use)>=40 and len(set(use))>=4)
def decision_files(arm):
    return [*layout_files(arm,PACKED),PACKED/arm/'selected.z']
def small_bank(arm):
    _,v=bundle(PACKED,arm)
    require(v['detail']['data']==digest(PACKED/arm/'selected.z'),'selection')
    return unpack_controls(PACKED/arm)
def pick_suffix(table,best):
    by=defaultdict(list)
    for t,r in best.items():
        if r['steps']>32:by[table[t]['family']].append(t)
    keys=[]
    for f,group in sorted(by.items()):
        require(len(group)>=8,'no 8 successes for long suffix in '+f)
        keys.extend(random.Random('E103-native-suffix/'+f).sample(sorted(group),8))
    require(len(set(keys))==len(keys)==80,'80 train suffixes')
    return keys
def suffixes(root,st,table,best):
    ids=pick_suffix(table,best)
    env=vars(pair_env()).copy()
    history112.extract(F/'native_suffix_probe.py',['trials'],env)
    net=mknet(st)
    sums={};cases={}
    for b in (2,8,16,32,0):
        m=Counter();sums[str(b)]=m
        for tid in ids:
            prefix=best[tid]['commands'][:-b] if b else ''
            records=env['trials'](net,table[tid],prefix,'103240/'+tid)
            n=sum(r['success'] for r in records[1:])
            m.update(maps=1,greedy=records[0]['success'],sampled=n,mixed=int(0<n<4),all_failed=int(n==0),
                physical_commands=sum(r['steps'] for r in records),prefilled_commands=5*len(prefix))
            cases[str(b)+'/'+tid]=dict(prefix=prefix,rides=records)
    file=save(root/'cases.z',zlib.compress(pack(cases),3))
    eligible=[b for b in (8,16,32) if sums[str(b)]['mixed']>=8 and sums[str(b)]['greedy']>sums['0']['greedy']]
    return dict(selected=ids,counts=sums,eligible=eligible,all=file)
def proof_suffix():
    cpu_only();root=X/'checks/suffix'/digest(Path(__file__))[:10]
    spec=read(F/'native-suffix/probe-result.json')
    before=unpack_controls(OLD)['native'];table=native_input(read(CASES)['native'])
    pin(root,dict(code=digest(Path(__file__)),actor=digest(checked_index()['D25']),bands=[2,8,16,32,0],seed=103240,train=80,per_task=5),
        [F/'native_suffix_probe.py',CASES,OLD/'selected.z',F/'native-suffix/probe-result.json'])
    report=suffixes(root,archival('D25'),table,before)
    save(root/'result.json',report)
    require(report['counts']==spec['counts'] and report['eligible']==spec['eligible'],'suffix calibration')
    save(root/'verified.json',dict(proof=digest(root/'result.json'),cases=2000,bands=report['eligible']))
    print(name(root),report['counts'],flush=True)
def register_suffix():
    root=FRESH
    plan=dict(sites=[2,8,16,32,0],seed=103240,per_task=5,train=80,teacher=pair_input(PARENT25),
              layout=read(LAYOUT/'verified.json')['raw'],source=read(PACKED/'verified.json')['detail']['data'],
              gate='>=8 mixed groups & more greedy finishes than full start',proof=read(X/'checks/suffix'/digest(Path(__file__))[:10]/'verified.json'))
    paired_register(root,plan,F_CODE)
def run_suffix(arm):
    setup();reg,spec=registered_spec(FRESH)
    opened=own_input(FRESH,arm,[*packed_parent(PARENT25,arm),*layout_files(arm),*decision_files(arm),*peer_inputs(FRESH,['complete'])])
    m,st,_,_=source_receipt(PARENT25,arm);maps,pr=bundle(LAYOUT,arm)
    bank=small_bank(arm)
    require(receipt(m)==spec['teacher'] and pr['raw']==spec['layout'] and spec['source']==digest(PACKED/arm/'selected.z'),'binding')
    data=suffixes(FRESH/arm,st['net'],native_input(maps['family']['native']),bank['native'])
    save(FRESH/arm/'read-set.json',sorted(opened))
    close(FRESH,arm,reg,data,dict(eligible=data['eligible'],counts=data['counts']))
    require(data['eligible'],'no eligible train suffix')
def actor(kind):
    if kind=='leaders':return transfer_input('W1')
    if kind in ('rollouts','peak'):return transfer_input('A11')
    if kind in ('suffix','rates'):return PARENT25
    raise KeyError(kind)
def inputs_more(kind,arm):
    files=[*raw_inputs(),*layout_files(arm),*packed_parent(actor(kind),arm)]
    if kind in ('leaders','rollouts'):
        files+=decision_files(arm)+[PAIRS/'first'/arm/'done.json',PAIRS/'first'/arm/'result.json',
               PAIRS/'first/registration.json',*peer_inputs(PAIRS/'first',['complete'])]
    if kind=='peak':files+=packed_parent(transfer_input('A11',131072),arm)
    if kind=='suffix':files+=decision_files(arm)+layout_files(arm,FRESH)
    return files
def ingredients(kind,arm=None):
    if arm:
        maps,pr=bundle(LAYOUT,arm)
        if kind in ('leaders','rollouts'):
            bank=small_bank(arm);root,rep=own_teacher('first',arm)
            labs=read(root/'result.json')['labels']['old' if kind=='leaders' else 'new']
            add=dict(goals=bank['goals']['bank'],labs=make_labelling(kind,maps,labs))
        elif kind=='suffix':add=dict(best=small_bank(arm)['native'],eligible=bundle(FRESH,arm)[0]['eligible'])
        else:add={}
    else:
        maps=dict(base=read(F/'train-pools.json'),family=read(CASES),retry=read(X/'checks/training-ids.json')['retry'])
        if kind in ('leaders','rollouts'):
            original=read(F/('leader-family' if kind=='leaders' else 'achieved34-rollout')/'calibration-result.json')
            labs=read(e(109)/'first/hist/result.json')['labels']['old' if kind=='leaders' else 'new']
            require({t for t,v in labs.items() if v['kind']=='recoverable'}=={t for t,v in original['labels'].items() if v['kind']=='recoverable'},'frontier labels')
            add=dict(goals=read(F/'achieved-goals/train.json'),labs=make_labelling(kind,maps,labs))
        elif kind=='suffix':add=dict(best=unpack_controls(OLD)['native'],eligible=read(F/'native-suffix/probe-result.json')['eligible'])
        else:add={}
    return maps,add
def align_scheduler(q,offset):
    base=type(q)
    class Shifted(base):
        def next(self):
            self.i+=self.local_shift
            pair=super().next()
            self.i-=self.local_shift
            return pair
    q.__class__=Shifted
    require(q.i==offset,'absolute cursor')
    q.local_shift=offset;q.i=0
def selection(kind,cfg,maps,add):
    seed=cfg['seed']
    if kind in ('rates','peak'):
        q,base=standard(dict(cfg,course='retry-16-groups'),maps['base'],maps['family'],dict(ids_by_name(maps['retry'])))
        return q,rows_of(base),None
    if kind in ('leaders','rollouts'):
        base={**maps['base'],**maps['family'],**{'goal-'+k:v for k,v in add['goals'].items()}}
        require(add['labs']['eligible'],'recoverable gate')
        ns=dict(random=random,Schedule=Schedule,OUT=X/'unused',read=lambda p:add['labs'],FRONT=FRONT)
        registered('leader_family.py','NativeFamilySchedule',ns)
        return ns['NativeFamilySchedule'](base,seed),rows_of(base),None
    if kind=='suffix':
        ns=dict(Schedule=Schedule,ARCHIVE=X/'unused',OUT=X/'unused',random=random,selected=contextvars.ContextVar('suffix'),
                read=lambda p:add,VARIANTS=SUFFIX,patch=patch,dataclass=dataclasses.dataclass,course=course,fit_pooled=NS['fit_pooled'])
        registered('native_suffix_course.py','SuffixSchedule Trip collect fit',ns)
        return ns['SuffixSchedule'](maps['family'],seed),native_input(maps['family']['native']),ns
    raise KeyError(kind)
def open_block(q,kind,c):
    if kind in ('rates','peak'):set_retry(q,c,[])
    else:q.begin_block(dict(c,course=FRONT) if kind=='rollouts' else c)
def historical_tape(a,n):
    with (F/'runs'/a/'groups.jsonl').open('rb') as f:
        for line in f:
            g=json.loads(line);yield g
            if g['commands']>=n:return
    raise ValueError('incomplete historical tape '+a)
def check_issue(q,row,cfg,kind):
    tid,k=q.next()
    require((tid,k)==(row['task'],row['kind']),[row['group'],kind,tid,k,row['task'],row['kind']])
    if hasattr(q,'observe_group'):q.observe_group(k,row['wins'],cfg['group'])
    if row['wins']!=cfg['group']:q.weak.add(tid)
def source_control(kind):
    maps,add=ingredients(kind)
    report={}
    for a,cfgs in series(kind).items():
        cfg=cfgs[0]
        q,rows,ns=selection(kind,cfg,maps,add)
        before=None;offset=0
        if kind=='peak':
            set_retry(q,src(R34)[0],[])
            for row in historical_tape(R34,65536):check_issue(q,row,cfg,kind)
            before=q.i
            require(before==446 and row['commands']==SHIFT,'parent')
            offset=row['commands']
            align_scheduler(q,before)
            extension=list(itertools.islice(historical_tape(R34,131072),before,before+16))
            require(len(extension)==16,'reference')
        it=historical_tape(a,cfgs[-1]['budget'])
        total=0;physical=0
        for c in cfgs:
            open_block(q,kind,c)
            while total<c['budget']:
                row=next(it)
                check_issue(q,row,c,kind)
                require(q.i==row['group'] and row['task'] in rows,'ordering')
                if kind=='peak' and q.i<=16:require(row['rides']==extension[q.i-1]['rides'],'prefix after Adam transfer')
                if kind=='suffix':
                    tid,n=ns['selected'].get();p=add['best'][tid]['commands'][:-n] if n else ''
                    require(all(r['commands'].startswith(p) for r in row['rides']),'physical prefix')
                    physical+=len(p)*c['group']
                total=row['commands']
        report[a]=dict(draws=q.i,commands=total,absolute=total+offset,shift=before,prefilled=physical,
                    prefix16=16 if before else None,thresholds=[v['budget']+offset for v in cfgs],state=fingerprint(qstate(q)))
    return report
def control_all():
    cpu_only();data={}
    for kind in ('rates','leaders','rollouts','peak','suffix'):
        x=source_control(kind)
        print(kind,len(x),sum(r['draws'] for r in x.values()),flush=True)
        data.update(x)
    save(X/'checks'/('outlets-'+digest(Path(__file__))[:10]+'.json'),data)
def budgets(c,kind,actual):
    if kind!='peak':return c
    n=c['budget']+SHIFT
    require(n in [131072,262144,524288] and n>actual,'registered total')
    return dict(c,budget=n-actual,reference=c['budget'],total=n)
def transfer_config(kind,original,b):
    # Hidden levels are never inputs. Replace old hashes with an explicit reference to newly materialized inputs.
    d={k:v for k,v in original.items() if k not in ('achieved_bank','frontier','family_bank','source_weights','selection_sha','suffix_registration')}
    return budgets(d,kind,b)
def config_inputs(maps,add):
    return dict(layout=sha(encode_material(maps)),derived=sha(encode_material(add)))
def prep_reg(kind):
    root=FEED/kind
    t=actor(kind)
    before=pair_input(t);old=source_receipt(t,'A')[1]['counters']['commands']
    values=[config_inputs(*ingredients(kind,s)) for s in ('A','B')];require(values[0]==values[1],'independent banks')
    programs=series(kind)
    plan=dict(kind=kind,inputs=values[0],start=before,abs_commands=old,protocol='original groups/updates, recorded cutoffs',
        order=list(programs),active={a:[transfer_config(kind,c,old) for c in row] for a,row in programs.items()},reference=programs,
        rule='R34 complete state with retained parent deck and shift in local counters' if kind=='peak' else 'weights only, fresh Adam; scratch means independent initialization')
    print(kind,paired_register(root,plan,[*F_CODE,*raw_inputs(),X/'resolved.json',X/'checks'/('outlets-'+digest(Path(__file__))[:10]+'.json')]),flush=True)
def reset_peak(l,q,state,cfg):
    h=install(l,q,state)
    absolute=l.commands
    offset=q.i
    align_scheduler(q,offset)
    l.commands=0;l.updates=0;l.last_loss=0.
    for group in l.optim.param_groups:group['lr']=cfg['learning_rate']
    require(l.optim.state and absolute+cfg['budget']==131072,'peak restore')
    return offset
def start_pair_fitter(kind,l,ns,add,c):
    fn=fast112.Forward(l)
    if kind in ('peak','rollouts','rates'):return fn,NS['fit_pooled']
    if kind=='suffix':
        ns['original_collect']=fn
        def driver(learner,row,group):
            tid,n=ns['selected'].get()
            require(row['task_id']==tid and group==4,'prefix alignment')
            prefix=add['best'][tid]['commands'][:-n] if n else ''
            return ns['collect'](learner,row,group,prefix)
        return driver,ns['fit']
    return fn,fast(l,c) or objectives.fit
def train_outlet(root,arm,reg,kind,maps,add,actor_state,a,cfgs,extension):
    m,st=actor_state[:2];c=cfgs[0];scratch=c['origin']=='scratch'
    parent='RANDOM-'+str(c['seed']) if scratch else m['semantic']
    q,rows,ns=selection(kind,c,maps,add)
    l=new_learner(None if scratch else st['net'],c)
    shift=reset_peak(l,q,st,c) if kind=='peak' else 0
    collect,fit=start_pair_fitter(kind,l,ns,add,c)
    tags=[];tape=b'';h={}
    for i,cfg in enumerate(cfgs):
        open_block(q,kind,cfg)
        parent,tape,h=block(root,arm,a,cfg,reg,parent,l,q,h,rows,tape,fit=fit,collect=collect,
            options=dict(absolute_group_offset=shift,initial=net_digest(l.net),mode=kind))
        if kind=='peak' and i==0:
            initial=[json.loads(line) for line in tape.splitlines()[:16]]
            require(len(initial)==16 and all(z['rides']==y['rides'] for z,y in zip(initial,extension,strict=True)),'different first 16 starts')
        if kind in ('rates','suffix','peak','rollouts'):require(l.updates==q.i*cfg['group']//2,'updates')
        cumulative=l.commands+(st['counters']['commands'] if kind=='peak' else 0)
        tags.append(dict(stage=tag(a,cfg['budget']),key=parent,commands=l.commands,updates=l.updates,groups=q.i,
                   cumulative=cumulative,absolute_groups=shift+q.i,threshold=cfg['budget'],reference=cfg.get('reference',cfg['budget'])))
    if kind=='peak':
        views={}
        for c in cfgs:
            local=c['reference'];prefix=[]
            for row in map(json.loads,tape.splitlines()):
                prefix.append(row)
                if row['commands']>=local:break
            views[local]=dict(groups=len(prefix),actual=prefix[-1]['commands'],reached=prefix[-1]['commands']>=local,
                         sha=sha(tape_text(prefix)),explicit='fixed local diagnostic, no added flush')
        save(root/arm/(a+'-diagnostic.json'),views)
    save(root/arm/'reports'/(a+'.json'),tags)
    return tags
def work_outlet(kind,arm):
    setup();root=FEED/kind;reg,plan=registered_spec(root)
    tags=[tag(a,c['budget']) for a,v in plan['active'].items() for c in v]
    opened=own_input(root,arm,[*inputs_more(kind,arm),*peer_inputs(root,tags)])
    maps,add=ingredients(kind,arm)
    require(config_inputs(maps,add)==plan['inputs'],'registered inputs')
    actor_state=source_receipt(actor(kind),arm)
    require(receipt(actor_state[0])==plan['start'],'parent')
    extension=None
    if kind=='peak':
        parent=actor_state[2]
        extended=source_receipt(transfer_input('A11',131072),arm)[2]
        require(extended.startswith(parent),'R34 continuity')
        extension=[json.loads(line) for line in extended[len(parent):].splitlines()[:16]]
    out={}
    for a in plan['order']:
        out[a]=train_outlet(root,arm,reg,kind,maps,add,actor_state,a,plan['active'][a],extension)
        gc.collect()
    save(root/arm/'read-set.json',sorted(opened))
    save(root/arm/'done.json',dict(registration=reg,outputs=out,commands=sum(r[-1]['commands'] for r in out.values()),updates=sum(r[-1]['updates'] for r in out.values())))
if __name__=='__main__':
    k=sys.argv[1]
    if k=='control':control_all()
    elif k=='screen-control':proof_suffix()
    elif k=='screen':
        if sys.argv[2]=='run':register_suffix();run_pair(Path(__file__),FRESH,[k])
        else:run_suffix(sys.argv[2])
    elif sys.argv[2]=='run':
        for s in k.split(','):prep_reg(s);run_pair(Path(__file__),FEED/s,[s])
    else:work_outlet(k,sys.argv[2])
