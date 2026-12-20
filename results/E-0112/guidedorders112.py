"""H-04 lines 6-8 only. A second signature pins the original controller, body selection,
recovery probes and individual evaluation assignments. No change to fitting or dev policy.
"""
from scope112 import *
import cutlist112,pinnedpicks112 as pin
PRE=pin.verify()
import guided112 as g,issuedcheck112 as ic,ordermask112 as mask,progressive112 as core
import contextlib
ENTRY=Path(__file__);BASE=X/'checks/protected-orders'/digest(ENTRY)[:10]
PLANS={'6':['R48','W48','N49','RN49','U46','E50','M1'],
       '7':['N49','RN49','E50','M1'],'8':['RN49','E50','M1']}
MAIN='da9c7844de63e0d57c2a0f2790152c67daedb667dd90dda49f592ebaad733408'
BACKUP='82c419d5866091ebb04ca6378c3134990a17e0444cd63ca5748ddc66aa313cb3'
FIRST='e2ae95f192a079b6393358cb59011a7074f8acd04351d9b754e2e2dbb6654694'
CERTS={
    "checks/assignment-integration/1943f4edd3/verified.json": "00fb3573255e4e04e45b490b7a18c7b382b70ccf51ef953f859a33ab2d457d51",
    "checks/assignment-tests/052c5d6711/verified.json": "99a4c0bce3fff418dab5884b35a4a15898aa26383d4993677d63eb86714be502",
    "checks/durable-owner/70c5329400/verified.json": "43c407ea1b2767212fbc726977fd04353a23bd5525ff2a7e90481e3438ebb5b5",
    "checks/late-restore/9aac6c8636/verified.json": "68e9dc06e67c2193ae000efc56403d30a3b993cad1273745818a0910ccdad543",
    "checks/late-parameter-binding/9a9e3c3ed7/verified.json": "0f12238dda1913cb79942b7b439ca414b4a26caa66816e7c5606e1902313ffb2",
    "checks/late-fit-transfer/ce921618b7/verified.json": "ff2ebeafa8704afc2800f21668c2b31476635ca120a6127515b4db027b21fe0e",
    "checks/late-mask-transfer/63c6e29c80/verified.json": "4849ac139ec400a7cd3ed88dda30510b2239873d141f0d62b9f2b10e66bb237d",
    "checks/order-mask/17cde8de15/verified.json": "71a5f9fa54f2af1e2923df31b3cb02451e76bac64a3a70bfc7f4bd6a17e5b188",
    "checks/selected-definitions/bbb587f8d9/inspection.json": "19dfbdabdbbd5b68cee9c99263bf96d98e928e9fa69b0ac16f85dea031d382f0"
}
def dependencies():
    seen={}
    witness='results/E-0112/checks/intent-fault/ce34805f9d/verified.json'
    required='e80a994f3b5fd5adcd543deeedc895085c476dae8b6947f2181865fdd5416720'
    for token,target in CERTS.items():
        p=X/token
        require(digest(p)==target,'control changed '+token)
        t=read(p)
        for f,h in t.get('code',t.get('sources',{})).items():
            require((f.endswith('.py')or (f==witness and h==required))and permitted(D/f)and not cutlist112.forbidden(D/f)and
                    digest(D/f)==h==seen.setdefault(f,h),'changed guard source '+f)
    require(seen.get(witness)==required,'missing original control')
    for f in (g.ENTRY,ic.ENTRY,g.owner.ENTRY,mask.ENTRY,mask.guard.ENTRY,mask.fg.ENTRY,mask.test.link.ENTRY,mask.test.audit.fix.ENTRY):
        require(seen[name(f)]==digest(f),'missing test coverage')
    require(pin.verify()==PRE,'resolution changed')
    return seen
def schedule():
    root=core.BASE
    master=root/'registration.json';archive=root/'before.json'
    require(digest(master)==MAIN and digest(archive)==BACKUP and digest(core.get(5)/'verified.json')==FIRST,'base inputs')
    record=read(master)
    for f,h in record['source'].items():
        require(permitted(D/f)and not cutlist112.forbidden(D/f)and digest(D/f)==h,'signature '+f)
    require(len(record['source'])==173 and len(read(archive)['files'])==823,'enrollment')
    plans={};assigned=set()
    for i,steps in PLANS.items():
        plan=record['spec']['plan'][int(i)]
        require(plan==core.rule(int(i))and steps==plan['remaining'],'suffix or anchor changed')
        targets=[name(core.get(int(i))/s/g.owner.LATE)for s in steps]
        anchor=root/'anchors'/(plan['anchor']+'.json')
        plans[i]=dict(plan=plan,anchor=digest(anchor),targets=targets)
        assigned.update(targets)
    require(len(assigned)==14 and core.work.seal is mask.test.trace.sf and core.m.learn is mask.s,'binding')
    authority=g.runner.validate()
    require(authority=='cb78edcf4f9e662d2ec3587ab1ca9593ad6eab798c14ad5df235c8dc4e986656','exclusive protocol')
    return dict(authority=authority,master=MAIN,previous=FIRST,archive=BACKUP,plans=plans,controller=digest(ENTRY),
        probe=CERTS,software=dependencies(),resolved=PRE,
        limits='Signed choices, seeds, budgets and previous order unchanged. Exactly the remaining 7+4+3 E-0018 dev measurements. No prior evaluation calls.')
def context(mode,sig):
    require(mode in PLANS,'not a planned continuation')
    return dict(authority=sig['authority'],key='progressive112-run-'+mode,guard=sha(pack(sig)),targets=set(sig['plans'][mode]['targets']))
def inspect(mode,sig):
    ctx=context(mode,sig);d=core.get(int(mode));hints={}
    targets=sig['plans'][mode]['targets']
    done=d/'verified.json';other=ic.ct.BASE/(mode+'.json')
    for j,f in enumerate(targets):
        hints[f]=[done,other,ic.BASE/(mode+'.json'),BASE/(mode+'.json')]
        for v in targets[j+1:]:
            b=(D/v).parent
            g.owner.normalized(b)
            if b.is_dir()and any(b.iterdir()):
                require(g.owner.present(g.owner.witness(D/f)),'later stage implies earlier measurement')
    state=g.prepare(core.work.seal,ctx,hints)
    require(set(targets[:len(state)])==set(state),'broken evaluation order')
    return ctx,state
def register():
    require(not BASE.exists(),'already registered')
    spec=schedule()
    for k in PLANS:
        ctx,state=inspect(k,spec)
        require(not state and not core.get(int(k)).exists() and not list(g.archived(ctx)),'existing outcome')
    # Authenticate the archive by its content-addressed objects before scheduling any work.
    archive=read(core.BASE/'before.json')
    sizes={}
    for v in archive['files'].values():
        key=v['sha256']
        require(re.fullmatch('[a-f0-9]{64}',key)and sizes.setdefault(key,v['bytes'])==v['bytes'],'bad object')
    require(len(sizes)==archive['objects']==817,'object count')
    for h,size in sizes.items():
        f=core.BASE/'files'/h
        require(f.resolve()==f and f.stat().st_size==size and digest(f)==h,'archived object '+h)
    require(spec==schedule(),'change during check')
    print(name(BASE),save(BASE/'registration.json',spec),len(spec['software']),len(sizes),flush=True)
def verified():
    spec=schedule();p=BASE/'registration.json'
    require(digest(p)==sha(pack(spec))and read(p)==spec,'unsigned additions')
    return spec
def publish(mode,ctx):
    # The body has returned. A second path verifies external claims and all original results.
    spec=verified();context2,state=inspect(mode,spec)
    require(context2==ctx and set(state)==ctx['targets'],'ownership coverage')
    root=core.get(int(mode));document=read(root/'verified.json')
    require(document['registration']==digest(root/'registration.json')and
            set(document['rows'])==set(PLANS[mode]) and
            all(digest(root/k/'verified.json')==v for k,v in document['rows'].items()),'incomplete row')
    child=read(root/'registration.json')['spec']
    require(child['master']==MAIN and child['plan']==spec['plans'][mode]['plan']and document['source']==spec['plans'][mode]['anchor'],'declared row')
    ic.confirm(mode,[(ctx,list(g.archived(ctx)),state,{k:g.booking(D/k)for k in state})])
    return dict(outcome=digest(root/'verified.json'),registration=ctx['guard'],claims=digest(ic.BASE/(mode+'.json')),count=len(state))
def run(mode):
    spec=verified();ctx,prior=inspect(mode,spec)
    require(not prior and not core.get(int(mode)).exists() and not list(g.archived(ctx)) and
            not g.owner.present(BASE/('started-'+mode+'.json')),'old job or partial state, review before recovery')
    for n in PLANS:
        if int(n)>=int(mode):continue
        row=read(BASE/(n+'.json'))
        require(row['proof']['registration']==ctx['guard']and row['proof']['outcome']==digest(core.get(int(n))/'verified.json')
                and row['proof']['claims']==digest(ic.BASE/(n+'.json')),'previous job')
    # Pre-launch leaf is outside the evaluation hierarchy; only a human-reviewed recovery may reuse it.
    start=BASE/('started-'+mode+'.json')
    start.parent.mkdir(parents=True,exist_ok=True)
    data=pack(dict(guard=ctx['guard'],targets=sorted(ctx['targets']),time=utc()))
    with start.open('xb') as f:
        require(f.write(data)==len(data),'launch write')
        f.flush();os.fsync(f.fileno())
    require(digest(start)==sha(data),'launch verification')
    events=[];masks=[];teacher=[]
    with mask.install(events,masks,teacher),g.install(core.work.seal,ctx,prior):
        g.runner.invoke('progressive112',['run',mode])
    require(not events and not masks and not teacher,'unexpected restoration in new contrast')
    proof=publish(mode,ctx)
    print('H-04',mode,save(BASE/(mode+'.json'),dict(proof=proof,launch=digest(start),restores=events,teacher=teacher,masks=masks)),flush=True)
def control(mode):
    sig=verified()
    ctx=context(mode,sig)
    result=publish(mode,ctx);previous=read(BASE/(mode+'.json'))
    require(previous['proof']==result and previous['launch']==digest(BASE/('started-'+mode+'.json')),'control')
    print(mode,sha(pack(previous)),len(ctx['targets']))
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['register']:register()
    elif len(args)==2 and args[0]in ('run','check')and args[1]in PLANS:
        if args[0]=='run':run(args[1])
        else:control(args[1])
    else:raise ValueError('only registered continuations')
