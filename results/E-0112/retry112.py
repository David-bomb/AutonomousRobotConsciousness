from curricula112 import *
import fast112
from types import SimpleNamespace
RETRY_CODE=COURSE_CODE+[Path(__file__),X/'fast112.py',F/'anchored_grpo.py']
BETAS={'retry-anchor-005':.05,'retry-anchor-020':.20}
PARAM=dict(torch=torch,token_loss=objectives.token_loss,tensors=course.trainer.tensors,update=objectives.update)
registered('anchored_grpo.py','criterion fitter',PARAM)
@torch.no_grad()
def calibrate(weights,rows,ids,dest,limit=720):
    seed=103064
    net=Navigator();net.load_state_dict(weights);net.eval()
    labels={};log=[]
    for i in range(0,limit,16):
        data=ids[i:i+16]
        result=NS['rides'](net,[rows[t] for b,t in data],0.,seed+i)
        items=[]
        for j,((band,t),r) in enumerate(zip(data,result,strict=True)):
            row=rows[t];x=dict(id=t,name=row['name'],band=band,family=row['family'],greedy=r)
            if not r['success']:
                for v in (.25,.5):x[str(v)]=NS['rides'](net,[row]*8,v,seed+i+j)
                labels[t]='sample_025' if any(r['success'] for r in x['0.25']) else 'only_050' if any(r['success'] for r in x['0.5']) else 'no_sampled_finish'
            else: labels[t]='greedy_success'
            items.append(x)
        log.append(save(dest/f"batch-{i//16:02d}.z",zlib.compress(pack(items),3)))
        if i%160==0:print(utc(),'training calibration',len(labels),dict(Counter(labels.values())),flush=True)
    require(len(labels)==limit,'incomplete calibration')
    save(dest/'labels.json',dict(labels=list(labels.items()),batches=log,teacher=initial_weights(weights),seed=seed))
    return labels
@torch.inference_mode()
def assess_train(net,rows,ids):
    """E-0101 evaluate, on train, in original label order. Avoid external writes."""
    tasks=[course.enriched(rows[t]) for b,t in ids]
    require(len(tasks)==len({r['name'] for r in tasks})==720,'cohort')
    records=[];was=net.training;net.eval()
    for i in range(0,len(tasks),32):
        active=[course.CourseRide(r) for r in tasks[i:i+32]]
        cache={}
        while active:
            views=[r.view() for r in active]
            new=list(dict.fromkeys(v for v in views if v not in cache))
            if new:cache.update(zip(new,net(*batch([observation(v) for v in new],'cuda')).argmax(1).tolist()))
            keep=[]
            for ride,view in zip(active,views):
                if ride.step(cache[view])[1]:records.append(ride.record())
                else:keep.append(ride)
            active=keep
    net.train(was)
    return records
def retry_context(labels,rows):
    require(len(labels)==720 and len({rows[k]['name'] for k in labels})==720,'IDs')
    failed={k for k,v in labels.items() if v!='greedy_success'}
    sampled={k for k,v in labels.items() if v in ('sample_025','only_050')}
    return failed,sampled
def selections(labels,rows,all_train,previous):
    failed,sampled=retry_context(labels,rows)
    known=set(labels)-failed
    if previous is not None:
        key={rows[k]['name']:k for k in labels}
        require(set(key)=={r['name'] for r in previous} and len(previous)==720,'previous labels')
        failed={key[r['name']] for r in previous if r['status']!='SUCCESS'}
        sampled.update(t['task'] for t in all_train if t['wins'] and t['task'] in labels)
    return dict(eligible=sorted(failed&sampled),old=sorted(known),lost=sorted(failed&known),n_fail=len(failed))
def schedule(cfg,base,family,ids,extra,labels=None):
    k=version(cfg);p=base.copy();seed=cfg['seed']
    if k in ('obstacle-bridge','service-bridge'):
        p.update(extra[k]);q=GEOM['ObstacleSchedule' if k.startswith('obs') else 'ServiceSchedule'](p,seed)
        q.recent=[]   # bounded manually, so no pickled deque
    elif k.startswith('linked-'):
        p.update(family)
        ns=dict(Schedule=Schedule,random=random,OUT=Path('unused'),read=lambda _:extra['linked'])
        registered('linked_course.py','LinkedSchedule',ns)
        q=ns['LinkedSchedule'](p,seed)
    elif k=='retry-rotate':
        p.update(family)
        ns=dict(RetrySchedule=retry_class(dict(ids_by_name(ids))),random=random,OUT=Path('unused'),read=lambda _:extra['rotation-index'])
        registered('direction_course.py','RotationSchedule',ns)
        q=ns['RotationSchedule'](p,seed)
        return q,rows_of(p|extra['rotations'])|rows_of(p)
    elif k=='retry-retention':
        p.update(family)
        require(labels is not None,'own labels')
        q=retainer(ids)(p,seed)
    else:q,p=standard(cfg,base,family,dict(ids_by_name(ids)))
    return q,rows_of(p)
def ids_by_name(ids):return ((t,b) for b,t in ids)
def retainer(ids):
    class CurrentRetention(retry_class(dict(ids_by_name(ids)))):
        def next(self):
            slot=self.i%10
            if slot in (3,4,5):
                self.i+=1
                return self.draw('retained-review' if slot==5 else 'lost-review')
            return super().next()
    return CurrentRetention
def choose(q,cfg,sel):
    key=version(cfg)
    if sel is None:begin(q,cfg);return
    # Variant and seed fix train-720 boundaries. Never consult another arm.
    schedule=sha(pack([cfg['budget'],cfg['seed'],sel]))
    require(q.decision!=schedule,'duplicate decision')
    q.decision=schedule;q.choices['targeted']=q.by_family(sel['eligible'])
    q.variant='retry-greedy' if key in BETAS or key=='retry-retention' else key
    q.decks={k:v for k,v in q.decks.items() if k[0]!='targeted'}
    q.family_decks.pop('targeted',None)
    if key=='retry-retention':
        old,lost=set(sel['old']),set(sel['lost'])
        require(old and lost<=old,'inapplicable retention cohort')
        for side,values in [('lost-review',lost or old),('retained-review',(old-lost) or old)]:
            q.choices[side]=q.by_family(sorted(values));q.family_decks.pop(side,None)
            q.decks={k:v for k,v in q.decks.items() if k[0]!=side}
def fitter(cfg,weights):
    k=version(cfg)
    if k in BETAS:
        saved=globals_rng()
        ref=Navigator().cuda();ref.load_state_dict(weights);ref.requires_grad_(False).eval();apply_rng(saved)
        return PARAM['fitter'](ref,BETAS[k])
    return loss_for(cfg)
def temperature(l,cfg):
    if 'temperature_after_bump' in cfg:return GEOM['after_bump'](l.net,cfg.get('temperature',.25),cfg['temperature_after_bump'])
    return NS['training_temperature'](l.net,cfg.get('temperature',.25))
def collector(l,cfg):
    if version(cfg)=='retry-bump':return NS['collect']
    return fast112.Forward(l)
def custom_recent():
    # Historical service and obstacle bridge: sliding window of the eight most recent matching groups.
    def update(q,label,wins,n):
        if label!=q.levels[q.level]:return
        q.recent.append(wins/n);q.recent=q.recent[-8:]
        if len(q.recent)==8:
            fraction=sum(q.recent)/8
            advance=fraction>=.7 and q.level<len(q.levels)-1
            retreat=fraction<=.2 and q.level>0
            if advance or retreat:
                q.level+=1 if advance else -1
                q.recent.clear()
    GEOM['ServiceSchedule'].observe_group=update
def regression():
    setup()
    plan=read(X/'resolved.json')['registrations']
    root=X/'checks'/('retention-'+digest(Path(__file__))[:10])
    base=read(F/'train-pools.json');fam=read(F/'family-frontier/train.json');ids=read(X/'checks/training-ids.json')['retry']
    labels=read(F/'greedy-retry/candidates.json')['labels'];p=base|fam
    require(list(labels)==[t for b,t in ids],'label order')
    a='grpo-g4-grpo-s95002-retry-retention';cfg=blocks(plan[a])[0]
    def previous(labels):
        ns=dict(Schedule=Schedule,random=random,defaultdict=defaultdict,OUT=F/'greedy-retry',read=lambda p:dict(labels=labels) if p.name=='candidates.json' else read(p),digest=digest)
        registered('retry_course.py','RetrySchedule',ns)
        ns['retry']=SimpleNamespace(OUT=ns['OUT'],RetrySchedule=ns['RetrySchedule'],BUDGETS=(65536,131072,262144,524288))
        registered('retention_course.py','RetentionSchedule',ns)
        o=ns['RetentionSchedule'](p,95002);o.begin_block(cfg)
        return o
    q,rows=schedule(cfg,base,fam,ids,None,labels);new=selections(labels,rows,[],None)
    choose(q,cfg,new);old=previous(labels)
    for i in range(1000):
        x=old.next();y=q.next();require(x==y,('selection',i))
        if i%3:old.weak.add(x[0]);q.weak.add(y[0])
    modified=labels.copy();modified[new['old'][0]]='no_sampled_finish'
    try:previous(modified)
    except AssertionError:pass
    else:raise ValueError('legacy count accepted')
    s=selections(modified,rows,[],None);q,_=schedule(cfg,base,fam,ids,None,modified);choose(q,cfg,s)
    require(len(s['old'])==468 and len(s['lost'])==0,'dynamic')
    for _ in range(240):q.next()
    try:choose(q,dict(cfg,budget=131072),dict(s,old=[],lost=[]))
    except ValueError:pass
    else:raise ValueError('empty cohort accepted')
    # Compare rolling class vs historical deque including saturation and retreats.
    extra={k:read(F/k/'train.json') for k in ('obstacle-bridge','service-bridge')}
    before=GEOM['ServiceSchedule'].observe_group
    custom_recent()
    pairs={}
    for k in extra:
        cla=GEOM['ObstacleSchedule' if k.startswith('obs') else 'ServiceSchedule']
        ctl=cla(base|extra[k],95002)
        alt,_=schedule(dict(course=k,seed=95002),base,fam,ids,extra)
        levels=[]
        for i in range(1000):
            x=ctl.next();require(x==alt.next(),k+' schedule')
            wins=16 if (i//200)%2==0 else 0
            before(ctl,x[1],wins,16);alt.observe_group(x[1],wins,16)
            require(ctl.level==alt.level and list(ctl.recent)==alt.recent,k+' progress')
            levels.append(ctl.level)
        pairs[k]=dict(ticks=len(levels),levels=sorted(set(levels)))
    out=dict(old=len(new['old']),changed=len(s['old']),same=1000,changed_checked=240,rejected_empty=True,legacy_assert=True,bridges=pairs)
    print(out,flush=True)
    save(root/'verification.json',out)
    with torch.inference_mode():
        labels0=calibrate(archival('B12'),rows,ids,root/'sample',16)
    expected=read(F/'greedy-retry/calibration/batch-00.json')
    got=json.loads(zlib.decompress((root/'sample/batch-00.z').read_bytes()))
    require(all(v==labels[k] for k,v in labels0.items()),'calibration')
    diff=Counter()
    for x,y in zip(expected,got,strict=True):
        for k,r in x.items():
            if k not in ('greedy','0.25','0.5'):require(r==y[k],'key');continue
            for u,v in zip(([r] if k=='greedy' else r),([y[k]] if k=='greedy' else y[k]),strict=True):
                require(u['commands']==v['commands'] and u['status']==v['status'],'calibration commands')
                diff.update([t for t in u if u[t]!=v.get(t)])
    print('sample 16',dict(diff),flush=True)
    save(root/'calibration.json',dict(exact_actions=True,different_fields=dict(diff)))
if __name__=='__main__':regression()
