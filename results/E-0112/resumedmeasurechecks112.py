"""M-65..70. Synthetic records only under an isolated root. No policies and no rollout calls."""
from scope112 import *
import cutlist112,resumedmeasure112 as m
from unittest.mock import patch
import types,contextlib,copy
ENTRY=Path(__file__);BASE=X/'checks/resumed-assessment-tests'/digest(ENTRY)[:10]
ROOT=BASE/'subjects'
ct=m.ct;ic=m.worker.ic;g=m.g;once=m.once;training=m.training;s=m.s
MARK=g.owner.EARLY;SEEDS=m.SEEDS
LOCK='bbc790111daa6e1eecde324da7304f8c784fa2bf17418b43594aa768ad9262fb'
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
        inject(training,R0=ROOT,REG=BASE/'source.json',PLAN=BASE/'logs.json',GATE=BASE/'issued-actors.json',
               FINISH=BASE/'trained.json')
        inject(training.vault,PLAN=BASE/'archive.json',REG=sha(pack(dict(test=True))))
        inject(training.prior,BASE=BASE/'earlier',PLAN=BASE/'earlier/logs.json')
        inject(training.r,OLD_PLAN=sha(b'earlier'))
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
    return target
def children(reg,plan):
    logs={};previous={};archive={};actors={};original=training.prior
    for i,n in enumerate(SEEDS,1):
        ctx=training.ctx(n,reg)
        old=ROOT/(n+'-2001-01-01T04-05-06.log');new=ROOT/(n+'-2001-01-01T04-05-07.log')
        events=[];claims={};grades={};published={}
        actors[n]=dict(pid=1700+i)
        with old.open('xb')as first,new.open('xb')as second:
            previous[n]=m.emit.initial(old,n,first);logs[n]=m.emit.initial(new,n,second)
            first.write(f'2001-01-01T04:05:06+00:00 A ready {1300+i}\n'.encode())
            second.write(f'2001-01-01T04:05:07+00:00 A ready {1700+i}\n'.encode())
            def remember(p,r,c):
                handle=first if not events else second
                line=b'OWNER50 '+pack(g.owner.document(p,r,c))+b'\n'
                require(handle.write(line)==len(line),'write event')
                handle.flush();os.fsync(handle.fileno())
                events.append(name(p))
            for tok,count in zip(m.worker.names(n),(2,5,4 if n==SEEDS[0]else 7),strict=True):
                p=D/tok;h,score=issue(p,ctx,remember,count)
                published[tok]=ct.publication(tok,h)
                if len(events)>1:claims[tok]=h
                if p.parent.name=='B12':done=save(ROOT/n/'A/done.json',dict(dev=score))
                else:grades[p.parent.name[:-1]]=score
            require(events==m.worker.names(n),'earlier order')
            second.write(b'INTENTS45 '+pack(dict(authority=DRIVER,key=ctx['key'],claims=claims))+b'\n')
        election=dict(chosen='normal',scores=grades)
        save(ROOT/n/'A/teacher.json',election);save(ROOT/n/'sync/A/elect.json',election)
        save(ROOT/n/'A/B00.json',dict(weights=sha(n.encode())))
        for t in m.expected(n):
            key=(D/t).parent
            save(ROOT/n/'sync/A'/(key.name+'.json'),dict(weights=actor(key)))
        archive[n]=dict(low5=dict(source=digest(old),log=previous[n]))
        plan['proof'][n]=dict(previous=published,log={name(old):digest(old),name(new):digest(new)},teacher=election,done=done,
                               start=dict(teacher=dict(initial=sha(('S1'+n).encode()))))
    save(training.PLAN,dict(logs=logs))
    parent=log_command(training.BATCH,{})
    plan['trees']=dict(command={name(parent):digest(parent)})
    plan['trained']=save(training.FINISH,plan['trees'])
    save(training.GATE,dict(workers=actors))
    save(original.PLAN,dict(logs=previous))
    save(training.vault.PLAN,dict(subjects=archive))
    for n in SEEDS:
        save(original.BASE/(n+'-start.json'),original.identity(n,training.r.OLD_PLAN,previous[n]))
        one=training.ctx(n,reg)
        snap=training.logs(one,read(training.vault.PLAN),read(training.PLAN))
        all_markers={k:digest(D/k) for k in m.worker.names(n)}
        plan['proof'][n]['coverage']=training.report_coverage(one,snap,all_markers)
    m.child_proofs(plan)
@contextlib.contextmanager
def branch_fault(plan,case):
    """Use a different directory per case so the good command is never overwritten."""
    location=BASE/'branch-faults'/case
    directory=location/'attempts'
    directory.mkdir(parents=True,exist_ok=True)
    original=D/next(iter(plan['trees']['command']))
    target=directory/original.name
    row=read(original)
    if case=='authority':row['authority']=TAG
    if case=='claims':row['claims']={'unexpected':TAG}
    if case=='null-claims':row['claims']=None
    expected={name(target):sha(pack(row))}
    if case=='changed':row['completed']='2001-01-01T04:05:07'
    if case!='missing':save(target,row)
    if case=='child':save(directory/(training.KEY+SEEDS[0]+'-unrequested.json'),row)
    if case=='duplicate':save(directory/(training.BATCH+'-duplicate.json'),row)
    if case=='partial':save(directory/(training.BATCH.upper()+'-extra.part'),b'{')
    receipt=location/'trained.json'
    trees=dict(command=expected)
    trusted=save(receipt,trees)
    with patch.object(g.runner,'BASE',location),patch.object(training,'FINISH',receipt),patch.object(m,'TRAINED',trusted):
        yield dict(plan,trees=trees,trained=trusted)
def branch_checks(ctx,plan,out):
    refused={}
    keys=[D/k for k in m.expected(SEEDS[0])[:2]]
    def request(p):return once.key(p.parent,OWNER,actor(p.parent),LABELS)
    for case in ('missing','changed','duplicate','child','partial','authority','claims','null-claims'):
        with branch_fault(plan,case) as damaged,patch.object(g,'publish') as publish:
            effect=[];send=m.request_channel(ctx,damaged,effect)
            before=reject(lambda:m.check_parent(damaged,DRIVER),'branch')
            reserve=reject(lambda:send(keys[0],request(keys[0]),ctx),'branch')
            accept=reject(lambda:m.confirm_ledger(ctx,damaged,out),'branch')
            require(not effect and not publish.called,'issued before rejection')
            refused[case]=dict(prepare=before,reserve=reserve,accept=accept,issued=len(effect))
    with branch_fault(plan,'mid-flight') as temporary,patch.object(g,'publish') as publish:
        effect=[];send=m.request_channel(ctx,temporary,effect)
        send(keys[0],request(keys[0]),ctx)
        save(g.runner.BASE/'attempts'/(training.KEY+SEEDS[1]+'-unexpected.json'),{})
        reject(lambda:send(keys[1],request(keys[1]),ctx),'branch')
        require(effect==[name(keys[0])]and publish.call_count==1,'continued after change')
    require(m.confirm_ledger(ctx,plan,out)==read(m.RECOVERED)['sources'],'changed good ledger')
    return dict(refused=refused,midflight=len(effect),source=plan['trees']['command'])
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
def index_faults(out):
    index=read(m.ACCEPT)['measurements']
    pubs=out['publications']
    m.validate_index(index,pubs)
    def earlier(rows):
        for key,entry in rows.items():
            h=pubs[name(D/key/g.owner.EARLY)]
            require(entry['marker']==h['release'] and entry['score']==read(D/key/'score.json'),'legacy')
    require(len(index)==28,'fixture size')
    key=name(ROOT/SEEDS[0]/'A/B03')
    other=name(ROOT/SEEDS[1]/'A/B01')
    extra=name(ROOT/SEEDS[0]/'A/B13')
    skipped=copy.deepcopy(index);del skipped[key]
    earlier(skipped)
    wrong=dict(skipped);wrong[extra]=index[key]
    added=dict(index);added[extra]=index[key]
    value=dict(index);value[key]=index[other]
    swapped=copy.deepcopy(index);swapped[key]['marker']='a'*64
    damaged=dict(pubs);del damaged[name(D/key/g.owner.EARLY)]
    results=dict(omitted=reject(lambda:m.validate_index(skipped,pubs),'incorrect measurement set'),
        replaced=reject(lambda:m.validate_index(wrong,pubs),'incorrect measurement set'),
        added=reject(lambda:m.validate_index(added,pubs),'incorrect measurement set'),
        wrong_value=reject(lambda:m.validate_index(value,pubs),'published result'),
        wrong_marker=reject(lambda:m.validate_index(swapped,pubs),'published result'),
        wrong_reference=reject(lambda:m.validate_index(index,damaged),'incorrect measurement set'))
    return dict(legacy_accepted=len(skipped),complete=len(index),refused=results)
def verify_reports(ctx,plan,out):
    approved=m.confirm_ledger(ctx,plan,out)
    require(len(approved)==6,'sources')
    z=read(m.AWARDS);modified=copy.deepcopy(z);modified['supplemental']=False
    wrong=copy.deepcopy(z);wrong['groups'][training.KEY+SEEDS[0]]['restored']={}
    wrong_member=copy.deepcopy(z);one=wrong_member['groups'][training.KEY+SEEDS[1]]
    one['reported']=one['claims']
    faults={}
    for key,altered in [('supplement',modified),('lost',wrong),('extra',wrong_member)]:
        with patch.object(m,'read',lambda f:altered if f==m.AWARDS else read(f)):
            faults[key]=reject(lambda:m.confirm_ledger(ctx,plan,out),'assigned reports')
    require(approved==m.confirm_ledger(ctx,plan,out),'changed real evidence')
    return dict(sources=approved,refused=faults)
def main():
    with sandbox(),patch.object(m,'TRAINED',None):
        save(ROOT/'registration.json',dict(spec=PLAN))
        reg=save(training.REG,dict(test=True))
        plan=dict(panel=sha(pack(LABELS)),targets={k:actor((D/k).parent)for n in SEEDS for k in m.expected(n)},proof={})
        children(reg,plan)
        m.TRAINED=plan['trained']
        tree=training.frozen_tree(ROOT)
        decl=dict(declaration=sha(pack(plan)),pilots={})
        ctx=m.task(TAG)
        locked,checks=report(ctx,plan,decl)
        extra=m.extension()
        require(len(extra)==144 and len(training.frozen_tree(ROOT))==len(tree)+144,'fixture extension count')
        training.overlay(ROOT,tree,extra)
        overlay_fault=reject(lambda:training.overlay(ROOT,tree,extra-{m.SUMMARY}),'unexpected file')
        with patch.object(m.gate,'verify',lambda r,t,n,*args:locked[str(n)]):
            sets,snap,assessed=m.combined(ctx,plan,decl)
            require(len(assessed['publications'])==28 and len({v['actor']for v in assessed['publications'].values()})==28,'actor coverage')
            faults=repeated(plan,assessed['pilots'])
            m.seed.validate('roots')
            counts=index_faults(assessed)
            m.worker.confirm('roots',sets,snap)
            check=read(m.AWARDS);claims=read(m.RECOVERED)
            require(check['count']==28 and check['supplemental']and claims['claims']==assessed['publications']and
                    [len(x[2])for x in sets]==[3,3,22]and len(claims['sources'])==6,'final count')
            supplemental=verify_reports(ctx,plan,assessed)
            parent=branch_checks(ctx,plan,assessed)
            require(assessed==m.combined(ctx,plan,decl)[2],'repeat check changed')
        sources={name(p):digest(p)for p in (training.REG,training.PLAN,m.AWARDS,m.RECOVERED,m.ACCEPT,m.SUMMARY)}
    require(digest(m.ENTRY)==LOCK,'driver drift')
    data=dict(input=LOCK,tool=digest(ENTRY),evidence=sources,assignments=checks,summary=faults,measured=28,measurements=counts,coverage=supplemental,branch=parent,added=len(extra),overlay=overlay_fault,
              actors=28,real_evaluations=0,scope='Fabricated one-step tapes, logs, owners and pilots. Real capsule and claim validators. No real panel, policy or training.')
    print(name(BASE),training.once_only(BASE/'verified.json',data),flush=True)
if __name__=='__main__':main()
