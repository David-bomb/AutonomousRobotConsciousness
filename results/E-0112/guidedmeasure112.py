"""M-04. Signed one-shot assessments after the two fresh B12 trajectories are committed.
Only the registered training probes, then B01..B11. Never run either teacher or B12 again.
"""
from scope112 import *
import cutlist112,pinnedpicks112 as pin
PRE=pin.verify()
import lockedseeds112 as training,earlyclocks112 as clocks
seed=training.seed;worker=training.worker;g=training.g;ct=training.ct
emit=training.emit;ready=training.ready;gate=training.gate;once=training.once
runner=training.runner;s=training.s;b=training.b
ROOT=training.R0;SEEDS=training.SEEDS
ENTRY=Path(__file__);BASE=X/'checks/fresh-assessments'/digest(ENTRY)[:10]
AUTH=BASE/'declaration.json';ROSTER=BASE/'registered.json';OPEN=BASE/'opening.json';FINISH=BASE/'verified.json'
INIT=seed.init.BASE/'verified.json';CLOCK=clocks.BASE/'roots.json'
SUMMARY=ROOT/'verified.json';FROZEN=ROOT/'frozen.json'
ACCEPT=seed.BASE/'roots.json';CLAIMS=ct.BASE/'roots.json';AWARDS=worker.ic.BASE/'roots.json'
RECOVERED=worker.ic.BASE/'recovered'/'roots.json'
LEDGER=X/'checks/seed-ledger/ef45975a5d/roots.json'
SCOPE=X/'checks/code-after-m1/ecc08a592e/roots.json'
PRIOR={training.ENTRY:'29157097d4850c16bc45bef98c4fe71923dc4aa25e5ec4dcb00f62c9fcaa95c2',
    training.REG:'bd54c46b1cfc35f50a7dfbaa04c5094201f611ebe0bb67db9c1e0a3aab4ff83a',
    training.TRIAL:'0e57939c34cba45e2afebe5b780562b6343065e59890e6bcd3fe757388129a07',
    seed.init.BASE/'reference.json':'7940c59e818c08cfa34ea63b81aa68adfaecd618e32fde2a1b690850d79ce037',
    X/'seedledger112.py':'ef45975a5d093ca42193c240e72bef220d7a6f22fc61cb021c9f482e3dbaf864',
    X/'postclosure112.py':'ecc08a592ee83c9d37e24454f764a55ba0ec63f729ac6d362c01e491ceeb94d7'}
def checked(p,h=None):return training.checked(p,h)
def missing(*paths):
    for p in paths:require(not g.owner.present(p),'existing evidence '+name(p))
def expected(n):
    return [name(ROOT/n/'A'/f'B{i:02}'/g.owner.EARLY)for i in range(1,12)]
def task(address):
    return dict(authority=runner.validate(),guard=address,key=training.MEASURE,targets={k for n in SEEDS for k in expected(n)})
def hints(ctx):
    return {f:[FROZEN,SUMMARY,ACCEPT,CLAIMS,AWARDS,RECOVERED,LEDGER,FINISH]for f in ctx['targets']}
def roster():
    return read(ROOT/'registration.json')['spec']
def prereg(trained,initial,clock):
    require(pin.verify()==PRE and ROOT==s.data('roots')==ct.ROOTS and training.MEASURE=='seedguard112-measure-roots','toolchain')
    signed={name(p):checked(p,h)for p,h in PRIOR.items()}
    for p,h in ((training.FINISH,trained),(INIT,initial),(CLOCK,clock)):checked(p,h)
    require(training.compare()==trained,'training changed')
    subjects=read(training.FINISH)['subjects'];verified=read(INIT);timing=read(CLOCK)
    require(set(subjects)==set(SEEDS)==set(verified['results'])==set(timing['subjects'])and
            verified['master']==digest(ROOT/'registration.json')and
            verified['reference']==digest(seed.init.BASE/'reference.json')and
            not timing['missing'] and not timing['different'] and timing['source']==digest(clocks.ENTRY)and
            timing['cohort']=='roots','training enrollment')
    proof={};targets={};old={}
    for n in SEEDS:
        v=subjects[n];one=timing['subjects'][n];rows=one['records']
        require(v['derived']==verified['results'][n] and int(n)==one['seed']==v['derived']['seed'] and
                v['election']['chosen']==one['selection'] and set(rows)==set(v['states'])and len(rows)==40,'fresh starts')
        for k,r in rows.items():
            state=v['states'][k];data=r['components'];obs=r['observation']
            require(data['receipt']==state['record']and data['sync']==state['sync']and data['payload']==state['state']and
                    data['semantic']==state['receipt']['key']and data['adam']==state['receipt']['parts']['adam']and
                    data['network']==state['receipt']['weights']and len(obs['clock'])==10 and
                    set(obs['clock'].values())=={data['updates']} and data['updates']==obs['updates'],'prior state')
        proof[n]=dict(done=v['done'],start=v['derived'],b12=v['states']['B12'],teacher=v['election'],
                      log=v['log'],transfer=v['transfer'],previous=v['releases'])
        require(set(v['releases'])==set(worker.names(n)),'earlier outcomes')
        old.update(v['releases'])
        for tok in expected(n):
            key=(D/tok).parent.name
            targets[tok]=v['states'][key]['receipt']['weights']
    require(not set(old)&set(targets)and len(old)==6 and len(targets)==22 and
        roster()['checkpoints']==[f'B{j:02}'for j in range(1,13)]and roster()['endpoint']=='B12','unexpected assignments')
    require(pin.verify()==PRE and checked(training.FINISH)==trained and checked(INIT)==initial and checked(CLOCK)==clock,'source change')
    return dict(driver=digest(ENTRY),trained=trained,initial=initial,clock=clock,registrations=signed,
           authority=runner.validate(),proof=proof,targets=targets,panel=sha(pack(seed.panel())),loader=PRE,
           scope='In registered order: train-only pilot for the subject, B01-B11 once, import earlier B12. No score filter.')
def proposed(declaration):
    report=roster()
    ids={n:sha(pack(gate.request(ROOT,report,int(n),declaration)))for n in SEEDS}
    return dict(declaration=declaration,pilots=ids,command=training.MEASURE)
def empty():
    missing(OPEN,FINISH,FROZEN,SUMMARY,ACCEPT,CLAIMS,AWARDS,RECOVERED,LEDGER)
    training.no_command(training.MEASURE)
    for n in SEEDS:gate.precheck(ROOT,int(n))
def check_register(address):
    checked(ROSTER,address)
    r=read(ROSTER);decl=checked(AUTH,r['declaration'])
    a=read(AUTH)
    require(sha(pack(prereg(a['trained'],a['initial'],a['clock'])))==decl and
            r==proposed(decl)and address==sha(pack(r)),'different registration')
    context=task(address)
    require(context['targets']==set(a['targets']),'manifest scope')
    for n in SEEDS:gate.signed(ROOT,roster(),int(n),decl,r['pilots'])
    return context,a,r
def enroll(trained,initial,clock):
    require(not BASE.exists(),'already issued')
    empty()
    plan=prereg(trained,initial,clock)
    token=sha(pack(plan))
    record=proposed(token)
    context=task(sha(pack(record)))
    require(g.prepare(once,context,hints(context))=={} and set(plan['targets'])==context['targets'],'prior claims')
    empty()
    for n in SEEDS:gate.signed(ROOT,roster(),int(n),token,record['pilots'])
    require(training.once_only(AUTH,plan)==token,'authorization')
    h=training.once_only(ROSTER,record)
    print(name(BASE),token,h,flush=True)
def request_channel(ctx,plan,progress):
    order=[token for n in SEEDS for token in expected(n)]
    _,owner=seed.label('roots')
    panel=seed.panel()
    require(not progress and len(order)==len(set(order))==22 and set(order)==ctx['targets']==set(plan['targets'])and
            plan['panel']==sha(pack(panel)),'incorrect schedule')
    def send(path,request,context):
        require(context is ctx and len(progress)<22 and name(path)==order[len(progress)],'out of order or previously evaluated')
        target=plan['targets'][name(path)]
        require(request==once.key(path.parent,owner,target,panel),'different actor or panel')
        g.publish(path,request,ctx)
        progress.append(name(path))
    return send
def previous_weight(group,p,plan):
    n=worker.seed_key(group)
    tok=name(p)
    require(tok in worker.names(n) and p==ROOT/n/'A'/p.parent.name/g.owner.EARLY,'wrong previous owner')
    marked=plan['proof'][n]['previous'][tok]
    w=read(ROOT/n/'sync/A'/(p.parent.name+'.json'))['weights']
    require(marked['actor']==w,'wrong previous weights')
    return w
def complete_table(plan,pilots):
    seq=[f'B{i:02}'for i in range(1,13)];course=roster()
    require(course['checkpoints']==seq and course['endpoint']=='B12'and
            list(map(str,course['seeds']))==list(SEEDS),'registered endpoints')
    arena=s.dev.panel();detours=sorted(n for n,v in arena.items()if v.skill=='detour')
    require(len(detours)==8,'classes')
    byseed={};final=[];maximum=[]
    for n in SEEDS:
        q=ROOT/n;result=q/'observed.json';record=read(result)
        require(set(record['scores'])==set(seq),'incomplete B scores')
        grade={}
        for tag in seq:
            token=name(q/'A'/tag/g.owner.EARLY)
            w=(plan['proof'][n]['previous'][token]['actor']if tag=='B12'else plan['targets'][token])
            grade[tag]=s.scan(arena,q/'A'/tag/'dev.json',w)
        require(pack(record['scores'])==pack(grade),'inconsistent B scores')
        win=max(seq,key=lambda k:grade[k]['wins'])
        end=grade['B12'];best=grade[win];gap=best['wins']-end['wins']
        comparison=s.online.compare(read(q/'A'/win/'dev.json'),read(q/'A/B12/dev.json'))
        pairing=checked(q/'paired.json',sha(pack(comparison)))
        original=plan['proof'][n]
        meta=dict(frozen=original['done'],S1=original['start']['teacher']['initial'],B00=read(q/'A/B00.json'),
                  chosen=original['teacher']['chosen'],pilot=pilots[n]['pilot'])
        answer=dict(master=digest(ROOT/'registration.json'),hash=pairing,record=meta,scores=grade,
                    best=win,terminal='B12',optimism=gap)
        require(sha(pack(answer))==digest(result),'different summary or tie rule')
        byseed[n]=dict(source=digest(result),scores=[grade[t]['wins']for t in seq],best=win,
                       wins=end['wins'],covered=len(end['detours']),optimism=gap,record=meta)
        final.append(end);maximum.append(best)
    report=dict(seeds=byseed,terminal=s.distribution(final,detours),best=s.distribution(maximum,detours),
                mean_gap=s.statistics.mean(r['optimism']for r in byseed.values()))
    require(pack(read(SUMMARY)['results'])==pack(dict(fresh=report)),'aggregate distribution')
    return report
def observed(ctx,plan,decl):
    require(checked(OPEN)==sha(pack(dict(setup=ctx['guard'],declaration=decl['declaration']))),'unrecognized start')
    frozen={n:checked(ROOT/n/'A/done.json',plan['proof'][n]['done'])for n in SEEDS}
    require(read(FROZEN)==dict(master=digest(ROOT/'registration.json'),proof=frozen),'different frozen cohort')
    stats=read(SUMMARY)
    require(stats['registration']==digest(ROOT/'registration.json') and stats['frozen']==checked(FROZEN),'summary changed')
    participants={}
    for n in SEEDS:
        report=gate.verify(ROOT,roster(),int(n),decl['declaration'],decl['pilots'])
        q=ROOT/n;record=read(q/'observed.json')
        require(record['record']['pilot']==report and record['record']['frozen']==frozen[n]and
                record['record']['chosen']==plan['proof'][n]['teacher']['chosen']and
                digest(q/'paired.json')==record['hash'] and record['terminal']=='B12'and
                record['scores']['B12']['tape']==read(q/'A/done.json')['dev']['tape']and
                stats['results']['fresh']['seeds'][n]['source']==digest(q/'observed.json'),'summary')
        participants[n]=dict(assessment=checked(q/'observed.json'),comparison=record['hash'],pilot=report,
                 artifacts={name(p):checked(p)for p in gate.files(ROOT,int(n))})
    complete_table(plan,participants)
    return participants
def combined(ctx,plan,decl):
    people=observed(ctx,plan,decl)
    separate=[];children={};collect={};reports={}
    _,owner=seed.label('roots')
    log=read(training.PLAN)['logs']
    for n in SEEDS:
        one=training.ctx(n,checked(training.REG))
        snap=emit.completed(one,log)
        require(snap['sources']==plan['proof'][n]['log'],'earlier log')
        issued=g.preflight(once,one,one['targets'],training.signals(ROOT/n,one['targets']),evidence=snap['owners'])
        require({f:ct.publication(f,val)for f,val in issued.items()}==plan['proof'][n]['previous'],'earlier result changed')
        children[n]=snap
        separate.append((one,snap['records'],issued,snap['where']))
    main=list(g.archived(ctx));marked=g.prepare(once,ctx,hints(ctx))
    require(len(main)==1 and main[0][1]['claims']==marked and len(marked)==22,'command receipts')
    separate.append((ctx,main,marked,{f:g.booking(D/f)for f in marked}))
    panel=seed.panel()
    require(sha(pack(panel))==plan['panel'],'panel')
    for group,entries,ready_now,paths in separate:
        seen,src=g.reports(group,entries)
        require(seen==ready_now and set(ready_now)==group['targets']and not set(collect)&set(ready_now),'unmatched claims')
        worker.ic.verify_external(group,paths)
        def weights(p):
            if group is ctx:return plan['targets'][name(p)]
            return previous_weight(group,p,plan)
        pre=ready.all_prior(group,ready_now,owner,panel,weights)
        for f,val in ready_now.items():
            published=ct.publication(f,val)
            require(published['release']==sha(pack(pre[f]))and published['actor']==weights(D/f),'capsule')
            collect[f]=published
        reports[group['key']]=dict(sources=src,claims=ready_now,guard=group['guard'],
            outside={f:[name(p),checked(p)]for f,p in paths.items()})
    require(len(collect)==28,'missing coverage')
    return separate,children,dict(pilots=people,publications=collect,assignments=reports)
def result(address):
    ctx,plan,decl=check_register(address)
    _,_,out=combined(ctx,plan,decl)
    signatures=read(ACCEPT);claims=read(CLAIMS);awards=read(AWARDS)
    require(signatures['summary']==checked(SUMMARY)and signatures['master']==seed.label('roots')[1] and
        signatures['teachers']=={n:plan['proof'][n]['teacher']['chosen']for n in SEEDS},'measurement tally')
    missing(RECOVERED)
    label,want=ct.expected('roots')
    require(label==ctx['key'] and want==set(out['publications'])and
            claims['claims']==out['publications'] and claims['count']==28 and claims['registration']==ctx['authority']and
            awards['declaration']==checked(CLAIMS) and awards['count']==28 and not awards['supplemental'],'different totals')
    require(set(awards['groups'])==set(out['assignments']),'roles')
    for k,j in out['assignments'].items():
        v=awards['groups'][k]
        require(v['commands']==j['sources']and v['guard']==j['guard']and v['reported']==j['claims']==v['claims']and
                not v['restored']and v['external']==j['outside'],'external records')
    for key,entry in signatures['measurements'].items():
        h=out['publications'][name(D/key/g.owner.EARLY)]
        require(entry['marker']==h['release'] and entry['score']==read(D/key/'score.json'),'published result')
    details={name(p):checked(p)for p in (AUTH,ROSTER,OPEN,SUMMARY,FROZEN,ACCEPT,CLAIMS,AWARDS,training.FINISH,INIT,CLOCK)}
    return dict(tool=digest(ENTRY),evidence=details,address=address,
                distribution=read(SUMMARY)['results']['fresh'],**out)
def run(address):
    empty()
    ctx,plan,decl=check_register(address)
    require(g.prepare(once,ctx,hints(ctx))=={},'earlier assignment')
    empty()
    document=dict(setup=address,declaration=decl['declaration'])
    training.once_only(OPEN,document)
    progress=[];send=request_channel(ctx,plan,progress)
    with gate.install(decl['declaration'],decl['pilots']),g.install(once,ctx,{},emit=send):
        require(checked(OPEN)==sha(pack(document))and checked(ROSTER)==address and
                checked(AUTH)==decl['declaration'],'changed setup')
        runner.invoke('seedguard112',['measure','roots'])
    require(progress==[tok for n in SEEDS for tok in expected(n)],'missing reservations')
    groups,snapshot,_=combined(ctx,plan,decl)
    missing(ACCEPT,CLAIMS,AWARDS,RECOVERED,FINISH)
    seed.validate('roots')
    worker.confirm('roots',groups,snapshot)
    report=result(address)
    print(name(BASE),training.once_only(FINISH,report),flush=True)
if __name__=='__main__':
    args=sys.argv[1:]
    require(len(args)>1 and all(re.fullmatch('[a-f0-9]{64}',v)for v in args[1:]),'sha args')
    if len(args)==4 and args[0]=='register':enroll(*args[1:])
    elif len(args)==2 and args[0]=='run':run(args[1])
    elif len(args)==2 and args[0]=='verify':print(name(BASE),checked(FINISH,sha(pack(result(args[1])))),flush=True)
    else:raise ValueError('unsupported mode')
