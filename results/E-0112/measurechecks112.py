"""M-65/M-66. Synthetic records only under an isolated root. No policies and no rollout calls."""
from scope112 import *
import cutlist112,guidedmeasure112 as m
from unittest.mock import patch
import types,contextlib,copy
ENTRY=Path(__file__);BASE=X/'checks/assessment-controls'/digest(ENTRY)[:10]
ROOT=BASE/'subjects'
ct=m.ct;ic=m.worker.ic;g=m.g;once=m.once;training=m.training;s=m.s
MARK=g.owner.EARLY;SEEDS=m.SEEDS
LOCK='6ac05fa916577770b4a054ba94129c5383c49aecfe5f2ecb986dbcb0d11fa256'
DRIVER=sha(b'synthetic-authority')
TAG=sha(b'synthetic-trial')
PLAN=dict(checkpoints=[f'B{j:02}'for j in range(1,13)],seeds=list(map(int,SEEDS)),endpoint='B12',scope='artificial')
LABELS=[dict(name='e18-dev-synthetic-'+str(j).zfill(3))for j in range(100)]
ARENA={r['name']:types.SimpleNamespace(skill='detour'if j<8 else 'other')for j,r in enumerate(LABELS)}
OWNER=dict(test=TAG)
def actor(d):return sha(name(d).encode('utf-8'))
def mockscan(arena,p,w):
    require(arena==ARENA and p.is_relative_to(ROOT)and actor(p.parent)==w,'synthetic address')
    rows=read(p)
    good=sorted(x['name']for x in rows if x['success'])
    return dict(file=name(p),tape=digest(p),weights=w,wins=len(good),solved=good,detours=[v for v in good if arena[v].skill=='detour'])
def contexts():
    return dict(ROOT=ROOT,OPEN=BASE/'opening.json',SUMMARY=ROOT/'verified.json',FROZEN=ROOT/'frozen.json',
           ACCEPT=BASE/'seed/roots.json',CLAIMS=BASE/'claims/roots.json',AWARDS=BASE/'issued/roots.json',BASE=BASE,
           RECOVERED=BASE/'issued/recovered/roots.json',LEDGER=BASE/'ledger/roots.json',FINISH=BASE/'finished.json',
           INIT=BASE/'init.json',CLOCK=BASE/'clock.json',AUTH=BASE/'auth.json',ROSTER=BASE/'roster.json',SCOPE=BASE/'closure.json')
@contextlib.contextmanager
def sandbox():
    require(not BASE.exists()and digest(m.ENTRY)==LOCK,'not pristine')
    with contextlib.ExitStack()as stack:
        def inject(mod,**attrs):stack.enter_context(patch.multiple(mod,**attrs))
        inject(m,**contexts())
        inject(training,R0=ROOT,REG=BASE/'source.json',PLAN=BASE/'logs.json')
        inject(ct,ROOTS=ROOT,BASE=BASE/'claims',START=BASE/'seed')
        inject(g.runner,BASE=BASE/'registry',validate=lambda:DRIVER)
        inject(g,INDEX=BASE/'index')
        inject(ic,BASE=BASE/'issued')
        inject(m.gate,BASE=BASE/'pilots')
        inject(m.seed,BASE=BASE/'seed',panel=lambda:LABELS,label=lambda group:(ROOT,OWNER))
        inject(s.early,setup=lambda:None)
        inject(s.dev,panel=lambda:ARENA)
        inject(s,config=lambda key:(ROOT,digest(ROOT/'registration.json'),PLAN),
               scan=mockscan,data=lambda key:ROOT)
        inject(s.online,dev_group=lambda:{k:v.skill for k,v in ARENA.items()})
        yield
def reject(fn,reason):
    try:fn()
    except ValueError as ex:
        require(reason in str(ex),'wrong refusal '+str(ex))
        return str(ex)
    raise ValueError('no refusal '+reason)
def issue(p,ctx,send,wins):
    require(p.is_relative_to(ROOT),'synthetic marker')
    folder=p.parent;w=actor(folder);request=once.key(folder,OWNER,w,LABELS)
    send(p,request,ctx)
    h=g.owner.publish(p,request,ctx)
    rows=[dict(name=r['name'],steps=1,success=int(j<wins),commands='0',bumps=0,status='toy',services=[],actual_return=0)
          for j,r in enumerate(LABELS)]
    once.seal(folder,request,rows)
    score=once.verify(folder,request,repair=True)
    save(folder.parents[1]/'sync/A'/(folder.name+'.json'),dict(weights=w))
    return h,score
def log_command(key,claims):
    stamp='2001-01-01T04:05:06'
    target=g.runner.BASE/'attempts'/(key+'-'+sha(stamp.encode())[:14]+'.json')
    save(target,dict(started=stamp,completed=stamp,authority=DRIVER,key=key,claims=claims))
def children(reg,plan):
    logs={}
    for n in SEEDS:
        ctx=training.ctx(n,reg);start=ROOT/(n+'-2001-01-01T04-05-06.log')
        events=[];claims={};grades={};previous={}
        with start.open('xb')as handle:
            logs[n]=m.emit.initial(start,n,handle)
            def remember(p,r,c):
                b=b'OWNER50 '+pack(g.owner.document(p,r,c))+b'\n'
                require(handle.write(b)==len(b),'write event')
                handle.flush();os.fsync(handle.fileno())
                events.append(name(p))
            for tok,count in zip(m.worker.names(n),(2,5,4 if n==SEEDS[0]else 7),strict=True):
                p=D/tok;h,score=issue(p,ctx,remember,count)
                previous[tok]=ct.publication(tok,h);claims[tok]=h
                if p.parent.name=='B12':done=save(ROOT/n/'A/done.json',dict(dev=score))
                else:grades[p.parent.name[:-1]]=score
            require(events==m.worker.names(n),'earlier order')
            handle.write(b'INTENTS45 '+pack(dict(authority=DRIVER,key=ctx['key'],claims=claims))+b'\n')
        election=dict(chosen='normal',scores=grades)
        save(ROOT/n/'A/teacher.json',election);save(ROOT/n/'sync/A/elect.json',election)
        save(ROOT/n/'A/B00.json',dict(weights=sha(n.encode())))
        plan['proof'][n]=dict(previous=previous,log={name(start):digest(start)},teacher=election,done=done,
                               start=dict(teacher=dict(initial=sha(('S1'+n).encode()))))
    save(training.PLAN,dict(logs=logs));log_command(training.BATCH,{})
def refusal(ctx,send,progress,plan):
    a,b=SEEDS;first=D/m.expected(a)[0];other=D/m.expected(b)[0]
    old=D/m.worker.names(a)[-1]
    require(old.parents[3]==ROOT and old.parents[2]==ROOT/a,'legacy parent evidence')
    owner=training.ctx(a,digest(training.REG))
    key=once.key(first.parent,OWNER,actor(first.parent),LABELS)
    result={}
    for k,target,q,reason in (
            ('foreign-weight',first,dict(key,weights=actor(other.parent)),'different actor'),
            ('foreign-panel',first,dict(key,panel='invalid'),'different actor'),
            ('wrong-owner',first,dict(key,owner=dict(other=True)),'different actor'),
            ('other-subject',other,key,'out of order'),
            ('other-slot',D/m.expected(a)[1],key,'out of order'),('old-B12',old,key,'out of order')):
        result[k]=reject(lambda:send(target,q,ctx),reason)
        require(not progress and not g.owner.present(g.booking(target))and
                all(not g.owner.present(g.booking(D/t)) for t in ctx['targets']),'premature claim')
    result['wrong-prior']=reject(lambda:m.previous_weight(owner,D/m.worker.names(b)[-1],plan),'wrong previous owner')
    past=BASE/'artificial-recovery.json'
    save(past,dict(simulated=True))
    with patch.object(m,'RECOVERED',past):
        result['prior-recovered']=reject(m.empty,'existing evidence')
        result['prior-summary']=reject(lambda:g.prepare(once,ctx,m.hints(ctx)),'external evidence')
    return result
def report(ctx,plan,decl):
    progress=[];send=m.request_channel(ctx,plan,progress)
    m.empty()
    require(g.prepare(once,ctx,m.hints(ctx))=={},'unexpected existing destination')
    refusal_log=refusal(ctx,send,progress,plan)
    save(m.OPEN,dict(setup=ctx['guard'],declaration=decl['declaration']))
    cohort=digest(ROOT/'registration.json');participants={};claims={}
    save(m.FROZEN,dict(master=cohort,proof={n:u['done']for n,u in plan['proof'].items()}))
    for n in SEEDS:
        q=ROOT/n;obj=plan['proof'][n];scores={}
        pilot,proof,request,before,after=m.gate.files(ROOT,int(n))
        for p in (pilot,proof,request,before,after):save(p,dict(synthetic=name(p)))
        checked=dict(control=digest(pilot),gate={'artificial':True},parent=n)
        participants[n]=checked
        meta=dict(frozen=obj['done'],S1=obj['start']['teacher']['initial'],B00=read(q/'A/B00.json'),chosen='normal',pilot=checked)
        for i,k in enumerate(PLAN['checkpoints']):
            d=q/'A'/k;tok=name(d/MARK)
            if k!='B12':
                # First subject has a deliberate tie for the top. Second wins at B12.
                count=(8 if i in (0,5)else 3)if n==SEEDS[0]else 2
                claims[tok],_=issue(d/MARK,ctx,send,count)
            scores[k]=mockscan(ARENA,d/'dev.json',actor(d))
        s.finish(q,cohort,PLAN,scores,meta)
    require(progress==[tok for n in SEEDS for tok in m.expected(n)],'schedule order')
    log_command(ctx['key'],claims)
    s.summary('roots')
    return participants,refusal_log
def repeated(plan,participants):
    n=SEEDS[0];file=ROOT/n/'observed.json'
    pristine=read(file);stats=read(m.SUMMARY)
    require(pristine['best']=='B01' and pristine['terminal']=='B12'and pristine['optimism']==4 and
            stats['results']['fresh']['terminal']['scores']==[4,7] and stats['results']['fresh']['best']['scores']==[8,7],'artificial reference')
    v=copy.deepcopy(pristine)
    del v['scores']['B03']
    baseline={p.name:digest(p)for p in (ROOT/n/'A/B03').iterdir()if p.is_file()}
    def earlier(p):
        return copy.deepcopy(v)if p==file else read(p)
    with patch.object(m.seed,'BASE',BASE/'prior-reader'),patch.object(m.seed,'read',earlier):
        m.seed.validate('roots')
    saved=BASE/'prior-reader/roots.json'
    require(len(read(saved)['measurements'])==28,'prior accepted')
    with patch.object(m,'read',earlier):
        outcome=reject(lambda:m.complete_table(plan,participants),'incomplete B scores')
    require(baseline=={p.name:digest(p)for p in (ROOT/n/'A/B03').iterdir()if p.is_file()},'prior assets changed')
    more=copy.deepcopy(pristine);more['scores']['B03']['wins']+=1
    with patch.object(m,'read',lambda p:copy.deepcopy(more)if p==file else read(p)):
        wrong=reject(lambda:m.complete_table(plan,participants),'inconsistent B scores')
    changed=copy.deepcopy(stats);changed['results']['fresh']['best']['scores'][0]+=2
    with patch.object(m,'read',lambda p:copy.deepcopy(changed)if p==m.SUMMARY else read(p)):
        wrong_stats=reject(lambda:m.complete_table(plan,participants),'aggregate distribution')
    # Test the real summary digest condition with a simulated alternative record.
    other=copy.deepcopy(pristine);other['best']='B06'
    with patch.object(m,'digest',lambda p:sha(pack(other))if p==file else digest(p)):
        tie=reject(lambda:m.complete_table(plan,participants),'different summary or tie rule')
    return dict(legacy=digest(saved),missing=outcome,wrong=wrong,distribution=wrong_stats,tie=tie,primary=baseline)
def main():
    with sandbox():
        save(ROOT/'registration.json',dict(spec=PLAN))
        reg=save(training.REG,dict(test=True))
        plan=dict(panel=sha(pack(LABELS)),targets={k:actor((D/k).parent)for n in SEEDS for k in m.expected(n)},proof={})
        children(reg,plan)
        decl=dict(declaration=sha(pack(plan)),pilots={})
        ctx=m.task(TAG)
        locked,checks=report(ctx,plan,decl)
        with patch.object(m.gate,'verify',lambda r,t,n,*args:locked[str(n)]):
            sets,snap,assessed=m.combined(ctx,plan,decl)
            require(len(assessed['publications'])==28 and len({v['actor']for v in assessed['publications'].values()})==28,'actor coverage')
            faults=repeated(plan,assessed['pilots'])
            m.seed.validate('roots')
            m.worker.confirm('roots',sets,snap)
            check=read(m.AWARDS);claims=read(m.CLAIMS)
            require(check['count']==28 and not check['supplemental']and claims['claims']==assessed['publications']and
                    [len(x[2])for x in sets]==[3,3,22]and len(claims['sources'])==4,'final count')
            require(assessed==m.combined(ctx,plan,decl)[2],'repeat check changed')
        sources={name(p):digest(p)for p in (training.REG,training.PLAN,m.AWARDS,m.CLAIMS,m.ACCEPT,m.SUMMARY)}
    require(digest(m.ENTRY)==LOCK,'driver drift')
    data=dict(input=LOCK,tool=digest(ENTRY),evidence=sources,assignments=checks,summary=faults,measured=28,
              actors=28,real_evaluations=0,scope='Fabricated one-step tapes, logs, owners and pilots. Real capsule and claim validators. No real panel, policy or training.')
    print(name(BASE),training.once_only(BASE/'verified.json',data),flush=True)
if __name__=='__main__':main()
