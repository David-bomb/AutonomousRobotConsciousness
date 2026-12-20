"""M-04. Execute only the two registered independent roots.
The untouched seedguard dispatch still owns learning, election, B12 and the original evaluation panel.
"""
from scope112 import *
import cutlist112,pinnedpicks112 as pin
PRE=pin.verify()
import seedguard112 as seed,completeadam112 as adam,childemit112 as emit,readyeval112 as ready,gatefix112 as gate
import contextlib,subprocess,copy
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/fresh-teachers'/digest(ENTRY)[:10]
worker=emit.worker;g=emit.g;ct=worker.ic.ct;once=ready.early
s=seed.s;b=s.early;runner=g.runner;R0=ct.ROOTS
SEEDS=('96101','96102')
INPUTS={
    "guidedseeds112.py":"bad764d31715e46f5d72b1c30f168542373abb4ebee438ab376e883bf52a1119",
    "checks/fresh-teachers/bad764d317/transfers.json":"6eb5a20810090c7f3ce42d6fc19793d7506728f575f4e9676c2a408edfb016bc",
    "checks/complete-early-adam/7b4cc9decd/verified.json": "6c020955af2a1289126684ab1467d33046cbec3a252306d931a8c4a9688e65fe",
    "checks/assignment-integration/1943f4edd3/verified.json": "00fb3573255e4e04e45b490b7a18c7b382b70ccf51ef953f859a33ab2d457d51",
    "checks/seed-transfer/fc3fe852e8/verified.json": "cc304b89e0e92a9ec7b4eec9dca8acb292981dd644a0e04c615ff3f04d4e3970",
    "checks/fresh-states/5adedde2f7/M1.json": "a649fc1ef6d112cc9086843539538da459f642774bc9616734647128aa63b176",
    "checks/redirected-workers/28766397de/verified.json": "eedc5b965d704de10bb29f30217a6f45ef117ae15c1b0014a04c682a0c9fab02",
    "checks/training-pilot-tests/cbc1e911ca/verified.json": "56b78066fd1928328a3d7948fd9f8c6212d17e3948e973f7b168e27ba90aa92d",
    "checks/dispersion-safety/5192d8ef34/registration.json": "ff93a66fbb13bc77dd175f8439d8b95687d3139add58581fb08bf944f20e7230",
    "checks/dispersion-safety/5192d8ef34/plan.json": "ecf0483f1f589626434663b1fe119f3f5eb193889555de1f312e649aaad7ccc8",
    "checks/dispersion/fcd9cbfbda/roots/registration.json": "98f50d394c0865044b0d4f76438cd59c85ce56fd3844fd11ea5e370a24a6f6a1",
    "checks/exclusive-extra/36d6b98fc3/registration.json": "cb78edcf4f9e662d2ec3587ab1ca9593ad6eab798c14ad5df235c8dc4e986656",
    "checks/code-after-m1/ecc08a592e/orders.json": "8488a899c3b2d51fb40f18bb59940deaf8c56172ee7d3e75014be41f2b1bbef8",
    "early/registration.json": "04a1505634fb5926c813918ebf52c359c9b2fbce0e84f2cb4206c2b74c751557",
    "checks/selected-definitions/bbb587f8d9/inspection.json": "19dfbdabdbbd5b68cee9c99263bf96d98e928e9fa69b0ac16f85dea031d382f0",
    "archive-v1/seal.json": "c0ca4156a3c6434ac24b4356f33587583272f8d5667b918c331e0c5f1750cb1f",
    "early/A/done.json": "ba56724156bf6023607ccbf7d9bea614a7d3a89086c6ecc30ab5d842a8f9f9ab",
    "early/B/done.json": "ba56724156bf6023607ccbf7d9bea614a7d3a89086c6ecc30ab5d842a8f9f9ab",
    "checks/concurrent-intent/3fac816620/verified.json": "edb187b368a3ea8e1d12b3f24e3a85a5caf1aa5afe0932a51ab114f241f5eb2c"
}
LINKS={
    "checks/start-binding/7aefed271f/registration.json": "27f81e0d89777705a7385c702bb6500b377529163ca0ee561da226750996a31e",
    "checks/start-binding/7aefed271f/6-result.json": "f55e50f72cbdcb5aabb497c10d891ad3e95cce0fe2f6042042a8920fb781bb77",
    "checks/start-binding/7aefed271f/7-result.json": "1db30523800a9c94fb84a24055e55458f07265ecb4837b4d02ac557666459d72",
    "checks/start-binding/7aefed271f/8-result.json": "4f8df24400ad115cd797d9f40a544d216d05dd42c2335e8bd9bcd5efc7f0c175"
}
CODE='completeadam completeadamtest earlyclocks seedguard seedload initverify seedcut oncechecks early engine bridge safeexec cutlist scope seedledger pools claimtrack pinnedpicks picks guided childlogs issued once claim issuedcheck childemit childemitchecks readyeval restorelinks restorechecks spread gatefix gatefault confirmtests exclusive replayrisk intentfault issuedtests'.split()
TRIAL=BASE/'transfers.json'
REG=BASE/'registration.json';START=BASE/'opening.json';PLAN=BASE/'logs.json';FINISH=BASE/'verified.json'
ADAM=X/'checks/complete-early-adam/7b4cc9decd/verified.json'
BATCH='seedguard112-branch-roots';MEASURE='seedguard112-measure-roots'
KEY='seedguard112-one-roots-'
def checked(p,h=None):
    require(g.owner.present(p),'missing '+name(p))
    result=digest(p)
    require(not h or result==h,'changed '+name(p))
    return result
def once_only(p,obj):
    require(not g.owner.present(p),'already issued '+name(p))
    p.parent.mkdir(parents=True,exist_ok=True)
    require(not g.owner.present(p),'changed destination')
    raw=pack(obj)
    with p.open('xb')as handle:
        require(handle.write(raw)==len(raw),'short launch')
        handle.flush();os.fsync(handle.fileno())
    return checked(p,sha(raw))
def ctx(n,h):
    require(n in SEEDS,'subject')
    return dict(authority=runner.validate(),guard=h,key=KEY+n,targets=set(worker.names(n)))
def no_command(key):
    require(not list(g.archived(dict(key=key))),'already reported '+key)
def first(n):
    base=R0/n
    g.owner.normalized(base)
    require(not base.exists(),'subject directory already present')
    require(not g.owner.present(BASE/(n+'-start.json')),'old worker start')
    for tok in worker.names(n):
        p=D/tok;g.owner.absence(p)
        require(not g.owner.present(g.booking(p)),'prior assignment')
    gate.precheck(R0,int(n))
    no_command(KEY+n)
def vacant():
    require(R0==s.data('roots') and {f.name for f in R0.iterdir()}=={'registration.json'},'registered root not empty')
    for n in SEEDS:first(n)
    for k in (BATCH,MEASURE):no_command(k)
    for p in (START,PLAN,FINISH,BASE/'exit.json',ct.BASE/'roots.json',worker.ic.BASE/'roots.json',seed.BASE/'roots.json'):
        require(not g.owner.present(p),'earlier root attempt '+name(p))
def dependencies():
    assert __debug__
    require(pin.verify()==PRE and seed.loaders is adam.base and adam.s is b and seed.safe is once and
           s.roads is gate.r and SEEDS==tuple(map(str,gate.SEEDS)),'different implementation')
    for f,h in {**INPUTS,**LINKS}.items():checked(X/f,h)
    for n in ('6','7','8'):
        v=read(X/'checks/start-binding/7aefed271f'/(n+'-result.json'))
        for f,h in v['files'].items():checked(D/f,h)
    require(checked(A/'manifest.json')==read(A/'seal.json')['manifest'],'before archive')
    require(read(seed.BASE/'plan.json')['backup']==checked(X/'checks/fresh-states/5adedde2f7/M1.json'),'M1 backup')
    owner=seed.master()
    original=read(b.ROOT/'registration.json')
    registration=read(R0/'registration.json')
    require(original['ordering']==b.STAGES and registration['spec']['seeds']==list(map(int,SEEDS))and
       registration['spec']['prototype']==digest(b.ROOT/'registration.json'),'cohort')
    signed={}
    for refs in (original['code'],original['data'],registration['source'],read(seed.BASE/'plan.json')['sources']):
        for k,h in refs.items():
            p=D/k
            require(name(p)==k and '..'not in p.parts and permitted(p)and not cutlist112.forbidden(p)
                   and p.resolve()==p and digest(p)==h and signed.setdefault(k,h)==h,'changed authorized dependency '+k)
    return dict(owner=owner,authority=runner.validate(),pin=PRE,inputs=INPUTS,earlier=LINKS,registered=signed,
        code={name(p):checked(p)for p in [ENTRY,*[X/(k+'112.py')for k in CODE]]})
def observe(l,st,only,tag,area):
    sync=area/'sync/A'/(tag+'.json')
    receipt=read(sync)
    require(receipt['parts']=={k:b.fingerprint(v)for k,v in st.items()}and
            receipt['weights']==b.initial_weights(st['net']),'wrong transition '+tag)
    before=b.fingerprint(st)
    adam.checked(l,st,only)
    require(before==b.fingerprint(st)and b.net_digest(l.net)==receipt['weights'] and
            len(l.optim.state)==(0 if only else 10),'transfer '+tag)
    return dict(only_weights=only,installed=b.fingerprint(b.capture(l)),source=before,clocks=len(l.optim.state))
DESTINATIONS=('Lambda1','low1','normal1','adapt1')
def fresh_actor(n,j):
    require(j in (1,2),'weights-only')
    b.setup(int(n))
    lr=.0001 if j==1 else .0003
    return b.model('grpo',lr)
def clean_state(st,j):
    require(j in (1,2)and not st['adam']['state']and
        all(x==0 for x in st['counters'].values())and
        len(st['adam']['param_groups'])==1 and st['adam']['param_groups'][0]['lr']==(.0001 if j==1 else .0003),'fresh recipient')
    return dict(initial=b.fingerprint(st),components={k:b.fingerprint(v)for k,v in st.items()},
                clocks=st['counters'],lr=st['adam']['param_groups'][0]['lr'])
def blank(n):
    return {DESTINATIONS[j]:clean_state(b.capture(fresh_actor(n,j)),j)for j in (1,2)}
def estimate(st,j,before=None):
    if j in (1,2):
        seedpoint=clean_state(before,j)
        installed=dict(before,net=st['net'])
    else:
        seedpoint=None
        installed={k:st[k] for k in ('net','adam','rng','counters')}
    prior=b.fingerprint(installed)
    if j==3:
        # Only the adaptation optimizer learning rate is reset after the chosen teacher.
        installed=copy.deepcopy(installed)
        installed['adam']['param_groups'][0]['lr']=.0001
    return dict(destination=DESTINATIONS[j],fresh=seedpoint,initial=b.fingerprint(installed),
                transfer=dict(source=b.fingerprint(st),installed=prior,only_weights=j in (1,2),clocks=0 if j in (1,2)else 10))
def require_transfer(r,expect,initial):
    require(pack(r)==pack(expect)and r['initial']==initial,'source or next state')
def apply_one(l,st,only,tag,area,j,fresh):
    before=b.capture(l)if only else None
    expect=estimate(st,j,before)
    if only:require(expect['fresh']==fresh[DESTINATIONS[j]],'different initialization')
    outcome=observe(l,st,only,tag,area)
    require(outcome==expect['transfer'],'installed state')
    return dict(tag=tag,**expect)
def at_train(call,tag,learner):
    require(call['destination']==tag and call['initial']==b.fingerprint(b.capture(learner)),'unexpected state before training '+tag)
def recheck(n,j,tag,st,item,contract):
    prior=b.capture(fresh_actor(n,j))if j in (1,2)else None
    expected=dict(tag=tag,**estimate(st,j,prior))
    require_transfer(item,expected,contract['initial'])
    if j in (1,2):require(contract['start']==expected['fresh']['clocks'],'nonempty new recipient')
def challenge():
    area=b.ROOT;n=read(area/'registration.json')['seed'];dest=area/'A'
    initial=blank(n);chosen=read(dest/'teacher.json')['chosen']
    out={};refusals={}
    for j,tag in enumerate(('U80','Lambda6','Lambda6',chosen+'5')):
        token=DESTINATIONS[j]
        _,st=seed.loaders.get(tag)
        only=j in (1,2)
        b.setup(n)
        l=fresh_actor(n,j)if only else b.model('sarsa',trace=True)if j==0 else b.model('grpo')
        with adam.install(),seed.loaders.install():
            transfer=apply_one(l,st,only,tag,area,j,initial)
            if j==3:l.optim.param_groups[0]['lr']=.0001
            at_train(transfer,token,l)
        contract=read(dest/token/'contract.json')
        recheck(n,j,tag,st,transfer,contract)
        alternate=copy.deepcopy(transfer)
        alternate['transfer']['installed']='0'*64
        try:recheck(n,j,tag,st,alternate,contract)
        except ValueError as ex:
            require(str(ex)=='source or next state','wrong refusal')
            refusals[token]=str(ex)
        else:raise ValueError('accepted false installed')
        out[token]=transfer
    return dict(links=out,refused=refusals)
def trial():
    require(not BASE.exists(),'already tried')
    b.setup()
    prior=dependencies();vacant()
    for n in SEEDS:
        command(n);context=ctx(n,sha(pack(prior)))
        require(g.preflight(once,context,set(),signals(R0/n,context['targets']),evidence={})=={},'preflight')
    expected=read(ADAM)['accepted']
    actual={}
    for tag in ('S1','U80','Lambda6','low5','normal5','adapt1','B12'):
        proof,state=seed.loaders.get(tag)
        only=tag=='Lambda6'
        with adam.install(),seed.loaders.install():
            require(b.apply is adam.checked,'guard order')
            b.setup()
            net=b.model('sarsa',trace=tag=='U80')if tag in ('S1','U80')else b.model('grpo')
            actual[tag]=observe(net,state,only,tag,b.ROOT)
            require(actual[tag]==expected[tag]and b.net_digest(net.net)==proof['weights'],'transfer drift '+tag)
    require(prior==dependencies()and actual==expected,'trial coverage')
    vacant()
    links=challenge()
    require(len(links['links'])==len(links['refused'])==4 and prior==dependencies(),'signed transitions')
    vacant()
    print(name(BASE),once_only(TRIAL,dict(controls=actual,prior=sha(pack(prior)),driver=digest(ENTRY),evidence=links)),flush=True)
def spec():
    b.setup()
    code=dependencies()
    evidence=read(TRIAL)['evidence']
    require(set(evidence['links'])==set(evidence['refused'])==set(DESTINATIONS)and
        read(TRIAL)==dict(controls=read(ADAM)['accepted'],prior=sha(pack(code)),driver=digest(ENTRY),evidence=evidence),'prerequisite')
    return dict(dependencies=code,trial=checked(TRIAL),seeds=list(SEEDS),
         stages=b.STAGES,targets={n:worker.names(n)for n in SEEDS},commands={n:command(n)for n in SEEDS},
         participants={n:blank(n)for n in SEEDS},
         reason='Fresh independent initializations. No restart, filtering or change to the original 40 budgets.',
         later='Measure B01-B11 separately after both B12 policies are frozen.')
def register():
    obj=spec();vacant()
    print(name(BASE),once_only(REG,obj),flush=True)
def verified():
    return checked(REG,sha(pack(spec())))
def entry_plan(stamp,h):
    return dict(registered=h,time=stamp,seeds=list(SEEDS),command=BATCH)
def recorded(h):
    value=read(START)
    require(value==entry_plan(value['time'],h)and checked(START)==sha(pack(value)),'opening')
    return value
def command(n):
    cmd=[sys.executable,'-B','-u','-X','utf8',str(seed.ENTRY),'one','roots',n]
    require(runner.worker_data('seedguard112',cmd)==[*cmd[:5],str(runner.ENTRY),'seedguard112','one','roots',n],'child arguments')
    return [*cmd[:5],str(ENTRY),'one',n]
def session(h,logs):
    return dict(opening=sha(pack(recorded(h))),registered=h,commands={n:command(n)for n in SEEDS},logs=logs)
def load_plan(h,address):
    require(checked(PLAN,address),'roster')
    t=read(PLAN)
    require(t==session(h,t['logs']) and checked(PLAN)==sha(pack(t)),'worker plan')
    emit.roster(t['logs'])
    return t
def identity(n,address,cert):
    return dict(seed=n,authorized=address,stdout=cert,entry=digest(ENTRY))
def dispatch(n,address):
    require(n in SEEDS,'seed')
    h=verified()
    plans=load_plan(h,address)
    cert=plans['logs'][n]
    first(n)
    context=ctx(n,h)
    tokens=context['targets']
    require(g.preflight(once,context,set(),signals(R0/n,tokens),evidence={})=={},'worker evidence')
    stream=emit.Channel(context,cert,sys.stdout.buffer)
    require(stream.floor==0,'log already used')
    path=BASE/(n+'-start.json')
    once_only(path,identity(n,address,cert))
    require(plans['commands'][n]==read(REG)['commands'][n] and Path(sys.argv[0])==ENTRY,'launch path')
    fresh=read(REG)['participants'][n]
    train=b.train
    calls=[];checked_steps=[];home=R0/n
    def before_train(tag,learner,*args,**kwargs):
        if tag in DESTINATIONS:
            j=DESTINATIONS.index(tag)
            require(len(checked_steps)==j and len(calls)==j+1,'unpaired transfer')
            at_train(calls[j],tag,learner)
            checked_steps.append(tag)
        return train(tag,learner,*args,**kwargs)
    def mark(l,st,weights_only=False):
        require(len(calls)<4 and weights_only==(len(calls)in (1,2)),'extra or wrong load')
        if len(calls)<3:tag=('U80','Lambda6','Lambda6')[len(calls)]
        else:
            t=read(home/'A/teacher.json')
            require(t==read(home/'sync/A/elect.json')and t['chosen']in ('normal','low'),'election')
            tag=t['chosen']+'5'
        require(len(calls)==len(checked_steps),'transfer order')
        calls.append(apply_one(l,st,weights_only,tag,home,len(calls),fresh))
    with adam.install(),patch.object(seed.loaders,'checked',mark),patch.object(b,'train',before_train),g.install(once,context,{},emit=stream.send):
        runner.invoke('seedguard112',['one','roots',n])
    stream.finish()
    require(len(calls)==4 and tuple(checked_steps)==DESTINATIONS,'transfers')
    once_only(home/'A/transfer-proof.json',dict(commands=address,done=digest(home/'A/done.json'),calls=calls))
def guarded_start(kernel,h):
    require(kernel is seed,'module')
    b.setup()
    base,owner=seed.label('roots')
    _,reg,config=s.config('roots')
    require(base==R0 and config['seeds']==[96101,96102]and owner['registration']==reg,'signed scope')
    stamp=recorded(h)['time'][:19].replace(':','-')
    jobs={};codes={}
    with contextlib.ExitStack()as stack:
        logs={};handles={}
        for n in SEEDS:
            first(n)
            dest=base/(n+'-'+stamp+'.log')
            require(not g.owner.present(dest),'past log')
            f=stack.enter_context(dest.open('xb'))
            handles[n]=f;logs[n]=emit.initial(dest,n,f)
        emit.roster(logs)
        authorization=session(h,logs)
        address=once_only(PLAN,authorization)
        require(load_plan(h,address)==authorization,'start')
        for n in SEEDS:first(n)
        try:
            for n in SEEDS:
                jobs[n]=subprocess.Popen([*command(n),address],stdout=handles[n],stderr=subprocess.STDOUT)
        finally:
            for n,job in jobs.items():codes[n]=job.wait()
            once_only(BASE/'exit.json',dict(plan=address,codes=codes))
        require(codes=={n:0 for n in SEEDS},'child exits '+str(codes))

def signals(home,tokens):
    return {p:[home/'A/done.json',home/'A/transfer-proof.json',home/'observed.json',home/'paired.json',
                home/'A/teacher.json',home/'sync/A/elect.json']for p in tokens}
def subject(n,h,address,plan):
    home=R0/n;d=home/'A';stamps=home/'sync/A';context=ctx(n,h)
    expected=identity(n,address,plan['logs'][n])
    start=checked(BASE/(n+'-start.json'),sha(pack(expected)))
    original=read(b.ROOT/'registration.json');base,owner=seed.label('roots')
    reg=home/'registration.json';entry=read(reg)
    s.check_subject(entry,original,int(n))
    require(base==R0 and entry==dict(original,seed=int(n),master=owner['registration'],roots=[int(n)]*2,
         base=entry['base'],comparison='independent subject, not a paired replicate',
         limits='B12 only. No reuse. Original quota and rule.',code={**original['code'],name(s.HERE):digest(s.HERE)}),'registration')
    regsha=checked(reg,sha(pack(entry)))
    snap=emit.completed(context,plan['logs'])
    no_command(KEY+n)
    prior=g.preflight(once,context,context['targets'],signals(home,context['targets']),evidence=snap['owners'])
    require(set(prior)==context['targets']and all(not g.owner.present(g.booking(D/t))for t in prior),'targets or dual proof')
    published=ready.all_prior(context,prior,owner,seed.panel(),lambda p:read(stamps/(p.parent.name+'.json'))['weights'])
    worker.ic.verify_external(context,snap['where'])
    require(g.reports(context,snap['records'])==(prior,snap['sources']),'command records')
    releases={tok:ct.publication(tok,val)for tok,val in prior.items()}
    for t in prior:
        require(published[t]['start']==prior[t]and releases[t]['release']==sha(pack(published[t])),'publication')
    scores={key:read(d/(key+'5')/'score.json')for key in ('low','normal')}
    chosen=min(('normal','low'),key=lambda k:(-scores[k]['wins'],scores[k]['bumps']/scores[k]['steps']))
    election=dict(chosen=chosen,scores=scores)
    require(election==read(d/'teacher.json')==read(stamps/'elect.json'),'chosen teacher')
    require({p.name for p in stamps.iterdir()}=={k+'.json'for k in b.STAGES},'stamps')
    proofs={};parent='RANDOM';b00=read(d/'B00.json')
    transfer=read(d/'transfer-proof.json')
    require(transfer['commands']==address and transfer['done']==digest(d/'done.json')and
            [r['tag']for r in transfer['calls']]==['U80','Lambda6','Lambda6',chosen+'5'],'transfers or plan')
    aggregate={k:0 for k in ('episodes','commands','updates','wins','nonconstant')}
    for index,tag in enumerate(b.STAGES):
        if tag=='elect':continue
        if tag=='B00':
            require(b00==read(stamps/'B00.json')and b00['teacher']==parent and b00['schedule']==digest(d/'pools.json'),'schedule')
            parent=digest(d/'B00.json');continue
        if tag=='normal1':parent=proofs['Lambda6']['receipt']['key']
        if tag=='adapt1':parent=proofs[chosen+'5']['receipt']['key']
        dest=d/tag
        # A first launch has no preceding generation. This check is stricter than recovery.
        slots=list(dest.glob('gen-*'))
        require(len(slots)==1,'additional generation on a fresh-only run '+tag)
        slot=slots[0]
        c=read(dest/'contract.json')
        require(c['parent']==parent and c['branch']==tag and c['registration']==regsha and
                c['unit']=='commands'and c['budget']==(65536 if index<5 else 8192),'chain '+tag)
        if tag=='B01':require(c['initial']==b00['fresh']and c['start']['commands']==c['start']['updates']==0,'fresh student')
        m,st,tape,extra=b.load(dest,c)
        result=s.wire.receipt(m)
        require(result==read(stamps/(tag+'.json'))and sha(tape)==m['tape']and digest(slot/'receipt.json')==sha(pack(m))and
                checked(slot/'COMMIT')==sha(sha(pack(m)).encode('ascii')),'confirmed state '+tag)
        require(extra['commands']>=c['budget']and extra['updates']>0 and
                all(m['end'][x]-c['start'][x]==extra[x]for x in ('commands','updates')),'work '+tag)
        for k in aggregate:aggregate[k]+=extra[k]
        for j,r in enumerate(transfer['calls']):
            if r['tag']!=tag:continue
            recheck(n,j,tag,st,r,read(d/DESTINATIONS[j]/'contract.json'))
        proofs[tag]=dict(contract=digest(dest/'contract.json'),path=name(slot),state=m['state'],receipt=result,
              record=digest(slot/'receipt.json'),commit=digest(slot/'COMMIT'),sync=digest(stamps/(tag+'.json')),
              work={k:extra[k]for k in aggregate})
        parent=m['semantic']
    require(len(proofs)==40 and read(d/'done.json')==dict(semantic=parent,dev=read(d/'B12/score.json'),
            inputs=sorted(name(f)for f in b.raw_inputs()),registration=regsha),'incomplete subject')
    startproof=seed.init.test(home,int(n),'A',owner['registration'])
    require(startproof['done']==digest(d/'done.json'),'seed proof')
    return dict(seed=n,registration=regsha,opened=start,log=snap['sources'],releases=releases,derived=startproof,
            start=read(d/'S1/contract.json')['initial'],b00=b00,election=election,dev=read(d/'B12/score.json'),
            transfer=digest(d/'transfer-proof.json'),done=digest(d/'done.json'),states=proofs,totals=aggregate)
def completed():
    h=verified();opening=recorded(h);address=checked(PLAN);roster=load_plan(h,address)
    finish=checked(BASE/'exit.json',sha(pack(dict(plan=address,codes={n:0 for n in SEEDS}))))
    (p,r),=g.archived(dict(key=BATCH))
    require(r==dict(authority=runner.validate(),key=BATCH,claims={},started=r['started'],completed=r['completed'])and
            opening['time']<=r['started']<=r['completed']and p.read_bytes()==pack(r),'parent command')
    rows={n:subject(n,h,address,roster)for n in SEEDS}
    require(len({t['start']for t in rows.values()}|{read(b.ROOT/'A/S1/contract.json')['initial']})==3 and
            len({t['b00']['weights']for t in rows.values()}|{read(b.ROOT/'A/B00.json')['weights']})==3,'reused initialization')
    require(verified()==h and roster==load_plan(h,address),'registration changed')
    return dict(registration=h,opened=checked(START),roster=address,exit=finish,
                command={name(p):digest(p)},subjects=rows)
def compare():
    v=completed()
    return checked(FINISH,sha(pack(v)))
def run():
    h=verified();vacant()
    once_only(START,entry_plan(utc(),h))
    with patch.object(runner,'guarded_roots',lambda m:guarded_start(m,h)):
        runner.invoke('seedguard112',['branch','roots'])
    result=completed()
    for n in SEEDS:gate.precheck(R0,int(n))
    print(name(BASE),once_only(FINISH,result),flush=True)
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['trial']:trial()
    elif args==['register']:register()
    elif args==['run']:run()
    elif args==['verify']:print(name(BASE),compare(),flush=True)
    elif len(args)==3 and args[0]=='one'and re.fullmatch('[0-9a-f]{64}',args[2]):dispatch(*args[1:])
    else:raise ValueError('unscheduled task')
