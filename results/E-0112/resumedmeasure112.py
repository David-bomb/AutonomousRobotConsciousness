"""M-04/M-65..70. One-shot assessments after both resumed B12 trajectories are committed.
Only the registered training probes, then B01..B11. Never run either teacher or B12 again.
"""
from scope112 import *
import cutlist112,pinnedpicks112 as pin
PRE=pin.verify()
import resumedteachers112 as training,earlyclocks112 as clocks
seed=training.seed;worker=training.worker;g=training.g;ct=training.ct
emit=training.emit;ready=training.ready;gate=training.gate;once=training.once
runner=training.runner;s=training.s;b=training.b
ROOT=training.R0;SEEDS=training.SEEDS
ENTRY=Path(__file__);BASE=X/'checks/resumed-assessments'/digest(ENTRY)[:10]
AUTH=BASE/'declaration.json';ROSTER=BASE/'registered.json';OPEN=BASE/'opening.json';FINISH=BASE/'verified.json'
INIT=seed.init.BASE/'verified.json';CLOCK=clocks.BASE/'roots.json'
SUMMARY=ROOT/'verified.json';FROZEN=ROOT/'frozen.json'
ACCEPT=seed.BASE/'roots.json';CLAIMS=ct.BASE/'roots.json';AWARDS=worker.ic.BASE/'roots.json'
RECOVERED=worker.ic.BASE/'recovered'/'roots.json'
LEDGER=X/'checks/seed-ledger/ef45975a5d/roots.json'
SCOPE=X/'checks/code-after-m1/ecc08a592e/roots.json'
TRAINED='58169d1e73a50e93f1d3efc7feebb971e397a7b43683878a079db49eb8c4fda9'
PRIOR={training.ENTRY:'bf45058da374cd44a98bd5c5d79c446b2853a2689fd25529c626dad20d9e984c',
    training.REG:'d48ec660790f15f241b67173acafe9f284e51c051e804447484acf49546a2b7c',training.TRIAL:'ef9aa2ebc56ddb67ddb0b6c7ae88a8be0add7b0984ad2d05683eaff3976ed972',
    training.PLAN:'043da91a50fa9e3ef08ae4ccb0049b65462f6bcf4e8b24cd1e461d1718685adf',training.GATE:'36ae30a004502aad6544b3ce6c422dbd31d0ed7449a7ecec76f73ed454d404e7',
    training.CASES:'02926d73f40fcd2250b45057350d6c77a6629fa8b75b33d7211a93ac36de2926',training.r.ENTRY:'4c988e2526c118fe74226bd9e922f8b8e774c857e59b7eb7ca0584625ded0191',
    training.vault.PLAN:training.r.INVENTORY,training.prior.ENTRY:'29157097d4850c16bc45bef98c4fe71923dc4aa25e5ec4dcb00f62c9fcaa95c2',
    training.prior.REG:training.vault.REG,training.prior.PLAN:training.r.OLD_PLAN,
    X/'guidedmeasure112.py':'6ac05fa916577770b4a054ba94129c5383c49aecfe5f2ecb986dbcb0d11fa256',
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
def extension():
    ids={SUMMARY,FROZEN}
    for n in SEEDS:
        home=ROOT/n
        ids.update(home/k for k in ('paired.json','observed.json','pilot-start.json','pilot-proof.json','training-pilot.json'))
        for tok in expected(n):
            marker=D/tok;folder=marker.parent
            ids.add(g.owner.witness(marker))
            ids.update(folder/k for k in (g.owner.EARLY,'dev.json','score.json','dev-capsule.json','dev-published.json'))
    require(len(ids)==144 and all(p.is_relative_to(ROOT)for p in ids),'unexpected addenda')
    return ids
def training_receipt(trained):
    require(trained==TRAINED and g.owner.present(training.FINISH),'wrong training receipt')
    raw=training.FINISH.read_bytes()
    require(sha(raw)==TRAINED,'changed training receipt')
    return json.loads(raw)
def branch_source(expected,authority):
    # Children reported to their own stdout. Only the empty parent attempt belongs here.
    directory=runner.BASE/'attempts'
    g.owner.normalized(directory)
    prefixes=(training.BATCH.casefold()+'-',training.KEY.casefold())
    paths=[p for p in directory.iterdir() if p.name.casefold().startswith(prefixes)]
    require(len(paths)==1 and set(expected)=={name(paths[0])},'wrong branch attempts')
    path=paths[0]
    require(checked(path)==expected[name(path)],'changed branch attempt')
    records=list(g.archived(dict(key=training.BATCH)))
    require(len(records)==1 and records[0][0]==path,'wrong branch report')
    row=records[0][1]
    require(row==dict(key=training.BATCH,authority=authority,claims={},
                      started=row['started'],completed=row['completed']) and
            sha(pack(row))==expected[name(path)],'invalid branch report')
    return {name(path):expected[name(path)]}
def check_parent(plan,authority):
    original=training_receipt(plan['trained'])['command']
    require(original==plan['trees']['command'],'different registered branch')
    return branch_source(original,authority)
def signed_trees(trained,expanded):
    body=training_receipt(trained)
    command=branch_source(body['command'],runner.validate())
    old=body['tree']
    require(len(old)==631 and all(sum((D/k).is_relative_to(ROOT/n)for k in old)==313 for n in SEEDS),'signed tree')
    plus=extension()if expanded else set()
    training.overlay(ROOT,old,plus)
    require(body['gate']==checked(training.GATE)and body['roster']==checked(training.PLAN)
       and body['exit']==checked(training.EXITS)and body['opened']==checked(training.START)and
       body['registration']==checked(training.REG)and body['archive']==training.r.VAULT and
       body['trial']==checked(training.TRIAL)and body['original']==training.vault.REG,'upstream identity')
    plan=read(training.PLAN)
    gate_key=training.barrier(body['registration'],body['roster'],plan)
    require(sha(pack(gate_key))==body['gate'],'barrier input')
    refs=[training.REG,training.START,training.PLAN,training.GATE,training.EXITS,
        *map(training.starting,SEEDS),*map(training.worker_ready,SEEDS),training.FINISH]
    require(len(set(refs))==10,'upstream entry count')
    training.exact_files(training.BASE,refs)
    return dict(command=command,root=sha(pack(old)),additional=sorted(map(name,extension())),controller={name(p):checked(p)for p in refs})
def child_proofs(plan):
    controls=read(training.PLAN)
    archive=read(training.vault.PLAN)
    output=[]
    for n in SEEDS:
        one=training.ctx(n,training.vault.REG)
        snap=training.logs(one,archive,controls)
        require(snap['sources']==plan['proof'][n]['log'],'earlier log')
        issued=g.preflight(once,one,one['targets'],training.signals(ROOT/n,one['targets']),evidence=snap['owners'])
        require({f:ct.publication(f,val)for f,val in issued.items()}==plan['proof'][n]['previous']and
            set(issued)==one['targets']and all(not g.owner.present(g.booking(D/t))for t in issued),'earlier result changed')
        original=training.report_coverage(one,snap,issued)
        require(original==plan['proof'][n]['coverage'],'earlier coverage')
        choice=plan['proof'][n]['teacher']
        require(choice==read(ROOT/n/'A/teacher.json')==read(ROOT/n/'sync/A/elect.json') and
                choice['scores']=={k:read(ROOT/n/'A'/(k+'5')/'score.json')for k in ('low','normal')},'earlier election')
        output.append((n,one,snap,issued))
    return output
def validate_index(index,publications):
    expected_tokens={k for n in SEEDS for k in [*worker.names(n),*expected(n)]}
    folders={name((D/k).parent) for k in expected_tokens}
    require(len(folders)==len(expected_tokens)==28 and set(publications)==expected_tokens and
            set(index)==folders,'incorrect measurement set')
    for key,entry in index.items():
        h=publications[name(D/key/g.owner.EARLY)]
        require(entry==dict(marker=h['release'],score=read(D/key/'score.json')),'published result')
def confirm_ledger(ctx,plan,out):
    missing(CLAIMS)
    signatures=read(ACCEPT);claims=read(RECOVERED);awards=read(AWARDS)
    require(signatures['summary']==checked(SUMMARY)and signatures['master']==seed.label('roots')[1] and
        signatures['teachers']=={n:plan['proof'][n]['teacher']['chosen']for n in SEEDS},'measurement tally')
    validate_index(signatures['measurements'],out['publications'])
    label,want=ct.expected('roots')
    observed=check_parent(plan,ctx['authority'])
    groups=out['assignments']
    require(set(groups)=={training.KEY+n for n in SEEDS}|{ctx['key']},'unexpected roles')
    for label_,row in groups.items():
        total=22 if label_==ctx['key']else 3
        require(len(row['claims'])==len(row['external'])==total and len(row['commands'])==1 and
                len(row['reported'])==(22 if total==22 else 2)and len(row['restored'])==(0 if total==22 else 1),'split')
        for key in ('commands','restored'):
            for path,h in row[key].items():
                require(path not in observed and checked(D/path)==h,'unknown source')
                observed[path]=h
    require(len(observed)==6 and label==ctx['key'] and want==set(out['publications']) and
        claims==dict(name='roots',sources=observed,registration=ctx['authority'],script=digest(ct.ENTRY),count=28,
                     claims=out['publications']),'recovered report')
    expected_award=dict(groups=groups,verifier=digest(ct.ENTRY),declaration=checked(RECOVERED),supplemental=True,
              location=name(RECOVERED.parent),count=28,source=digest(worker.ic.ENTRY),kernel=digest(g.ENTRY))
    require(awards==expected_award,'assigned reports')
    return observed
def prereg(trained,initial,clock,expanded=False):
    require(pin.verify()==PRE and ROOT==s.data('roots')==ct.ROOTS and training.MEASURE=='seedguard112-measure-roots','toolchain')
    signed={name(p):checked(p,h)for p,h in PRIOR.items()}
    for p,h in ((training.FINISH,trained),(INIT,initial),(CLOCK,clock)):checked(p,h)
    trees=signed_trees(trained,expanded)
    subjects=training_receipt(trained)['subjects'];verified=read(INIT);timing=read(CLOCK)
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
                      log=v['log'],transfer=v['transfer'],previous=v['releases'],coverage=v['coverage'])
        require(set(v['releases'])==set(worker.names(n)),'earlier outcomes')
        old.update(v['releases'])
        for tok in expected(n):
            key=(D/tok).parent.name
            targets[tok]=v['states'][key]['receipt']['weights']
    require(not set(old)&set(targets)and len(old)==6 and len(targets)==22 and
        roster()['checkpoints']==[f'B{j:02}'for j in range(1,13)]and roster()['endpoint']=='B12','unexpected assignments')
    require(pin.verify()==PRE and checked(training.FINISH)==trained and checked(INIT)==initial and checked(CLOCK)==clock,'source change')
    child_proofs(dict(proof=proof))
    return dict(driver=digest(ENTRY),trained=trained,initial=initial,clock=clock,registrations=signed,trees=trees,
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
def check_register(address,expanded=False):
    checked(ROSTER,address)
    r=read(ROSTER);decl=checked(AUTH,r['declaration'])
    a=read(AUTH)
    require(sha(pack(prereg(a['trained'],a['initial'],a['clock'],expanded)))==decl and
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
    check_parent(plan,context['authority'])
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
        check_parent(plan,ctx['authority'])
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
    check_parent(plan,ctx['authority'])
    people=observed(ctx,plan,decl)
    separate=[];children={};collect={};reports={}
    _,owner=seed.label('roots')
    for n,one,snap,issued in child_proofs(plan):
        children[n]=snap
        separate.append((one,snap['records'],issued,snap['where']))
    main=list(g.archived(ctx));marked=g.prepare(once,ctx,hints(ctx))
    require(len(main)==1 and main[0][1]['claims']==marked and len(marked)==22,'command receipts')
    separate.append((ctx,main,marked,{f:g.booking(D/f)for f in marked}))
    panel=seed.panel()
    require(sha(pack(panel))==plan['panel'],'panel')
    for group,entries,ready_now,paths in separate:
        evidence,add=worker.ic.reconcile(group,entries,ready_now)
        require(evidence['claims']==ready_now and set(ready_now)==group['targets']and not set(collect)&set(ready_now),'unmatched claims')
        if group is ctx:require(not add and evidence['reported']==ready_now,'new missing reports')
        else:require(len(add)==1 and evidence==plan['proof'][worker.seed_key(group)]['coverage'],'prior proof changed')
        worker.ic.verify_external(group,paths)
        def weights(p):
            if group is ctx:return plan['targets'][name(p)]
            return previous_weight(group,p,plan)
        pre=ready.all_prior(group,ready_now,owner,panel,weights)
        for f,val in ready_now.items():
            published=ct.publication(f,val)
            require(published['release']==sha(pack(pre[f]))and published['actor']==weights(D/f),'capsule')
            collect[f]=published
        reports[group['key']]=dict(evidence,guard=group['guard'],
            external={f:[name(p),checked(p)]for f,p in paths.items()})
    require(len(collect)==28,'missing coverage')
    return separate,children,dict(pilots=people,publications=collect,assignments=reports)
def result(address):
    ctx,plan,decl=check_register(address,True)
    _,_,out=combined(ctx,plan,decl)
    facts=confirm_ledger(ctx,plan,out)
    details={name(p):checked(p)for p in (AUTH,ROSTER,OPEN,SUMMARY,FROZEN,ACCEPT,RECOVERED,AWARDS,training.FINISH,INIT,CLOCK)}
    extra={name(p):checked(p)for p in extension()}
    require(len(extra)==144 and signed_trees(plan['trained'],True)==plan['trees'],'unexpected overlay')
    return dict(tool=digest(ENTRY),evidence=details,address=address,sources=facts,overlay=extra,
                distribution=read(SUMMARY)['results']['fresh'],**out)
def run(address):
    empty()
    ctx,plan,decl=check_register(address)
    require(g.prepare(once,ctx,hints(ctx))=={},'earlier assignment')
    empty()
    check_parent(plan,ctx['authority'])
    document=dict(setup=address,declaration=decl['declaration'])
    training.once_only(OPEN,document)
    progress=[];send=request_channel(ctx,plan,progress)
    with gate.install(decl['declaration'],decl['pilots']),g.install(once,ctx,{},emit=send):
        require(checked(OPEN)==sha(pack(document))and checked(ROSTER)==address and
                checked(AUTH)==decl['declaration'],'changed setup')
        check_parent(plan,ctx['authority'])
        runner.invoke('seedguard112',['measure','roots'])
    require(progress==[tok for n in SEEDS for tok in expected(n)],'missing reservations')
    groups,snapshot,reporting=combined(ctx,plan,decl)
    missing(ACCEPT,CLAIMS,AWARDS,RECOVERED,FINISH)
    seed.validate('roots')
    validate_index(read(ACCEPT)['measurements'],reporting['publications'])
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
