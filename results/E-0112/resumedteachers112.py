"""M-67. Resume the two interrupted prefixes, with a separate run address and no repeat of low5."""
from scope112 import *
import cutlist112,resumeprefix112 as r
from resumeprefix112 import prior,b,seed,s,adam,worker,once,runner,g,ct,emit,ready,gate,SEEDS,R0,vault
import contextlib,subprocess,time,copy
from unittest.mock import patch
ENTRY=Path(__file__)
BASE=X/'checks/resumed-teachers'/digest(ENTRY)[:10]
TRIAL=r.BASE/'verified.json';DRY='ef9aa2ebc56ddb67ddb0b6c7ae88a8be0add7b0984ad2d05683eaff3976ed972'
DRIVER='4c988e2526c118fe74226bd9e922f8b8e774c857e59b7eb7ca0584625ded0191'
REG=BASE/'registration.json';START=BASE/'opening.json';PLAN=BASE/'logs.json';FINISH=BASE/'verified.json'
GATE=BASE/'ready.json';EXITS=BASE/'exit.json';WAIT=600
BATCH,MEASURE,KEY=prior.BATCH,prior.MEASURE,prior.KEY
checked,once_only,ctx,no_command,signals=prior.checked,prior.once_only,prior.ctx,prior.no_command,prior.signals
DESTINATIONS,recheck=prior.DESTINATIONS,prior.recheck
TAGS=[k for k in b.STAGES if k not in ('elect','B00')]
def proof(n):return R0/n/'A/resumed-transfers.json'
def starting(n):return BASE/(n+'-start.json')
def worker_ready(n):return BASE/(n+'-ready.json')
import engine112 as engine,io,collections
LOADER=engine.load
BASE_INVENTORY=X/'checks/confirmed-coverage/5dac72955a/inventory.json'
PROVEN='7e0c436bcbea5ab33afa5b154f781d5ca46cfb1ed163202a8dc3ec7bd67b85fe'
PREVIOUS_CASES=X/'checks/resume-cases/a235c98b36/verified.json'
PREVIOUS_SHA='b225ab636463bcee4628da63a29eb84fd08709fd2e6d84554ee8a3f9c1ac9df9'
PREVIOUS_DRIVER=X/'checks/retained-source/a235c98b365f77612e276142842dbd1d91d6583d5fe2e03a0bdbf9ee687cd449/resumedteachers112.py'
BEFORE={"valid":"8f4aa3c04c61ec8c82959b8a8b7af2cff0cb4861c3364eef15573bfab54dec69","weights":"4276d2e7fc324fa7610ec07a6c8b5fab12aba9c8c40155f97a6af8b8432ade40","owner":"2d7a917bcf30a45c4cac2b8908d7ec50aa0a879dcb0fb5a820bfcc31631c9fb4","panel":"3865629902a66d05f77ab2ae7ffa2ea85bf41acf74a2afc4d1c393f9a47635e5"}
def end_of(state):
    return dict(live=b.fingerprint({k:state[k] for k in ('net','adam','rng','counters')}),clock=state['counters'])
def continuity(tag,c,ends,chosen=None):
    if tag in ('S1','B01','low1','normal1'):
        require(all(q==0 for q in c['start'].values()),'fresh clock '+tag)
        return 'fresh'
    source=chosen+'5' if tag=='adapt1'else TAGS[TAGS.index(tag)-1]
    require(c['start']==ends[source]['clock'],'clock mismatch '+tag)
    if tag!='adapt1':require(c['initial']==ends[source]['live'],'live mismatch '+tag)
    return source
def derived_counts(c,st,tape):
    rows=[json.loads(line) for line in tape.splitlines()]
    groups=collections.defaultdict(set)
    if c['kind']=='grpo':
        for row in rows:groups[row['grpo_group']].add(row['actual_return'])
        require(c['width']==4 and len(groups)==st['queue']['i'],'group counter')
    else:require(c['width']==1,'non-grouped')
    require(len(rows)==st['queue']['i']*c['width'],'draw totals')
    return dict(commands=sum(len(row['commands'])for row in rows),episodes=len(rows),
                updates=st['counters']['updates']-c['start']['updates'],drawn=st['queue']['i'],
                retries=len(st['queue']['retries']),wins=sum(row['success']for row in rows),
                nonconstant=sum(len(v)>1 for v in groups.values()))
def checked_counts(observed,extra):
    require(all(type(extra[k])is int and extra[k]==v for k,v in observed.items()),'tape counters')
def prepared(p,reg,owner,panel):
    folder=p.parent;home=folder.parent.parent
    tag=folder.name
    require(p.name==g.owner.EARLY and tag in ('normal5','B12','low5') and
            folder.parent==R0/home.name/'A' and home.name in SEEDS,'incorrect request path')
    c=read(folder/'contract.json')
    require(c['branch']==tag and c['registration']==reg and c['budget']==8192 and c['kind']=='grpo' and
            checked(folder/'contract.json')==sha(pack(c)),'evaluated contract')
    slots=list(folder.glob('gen-*'))
    require(len(slots)==1 and re.fullmatch('gen-[a-f0-9]{32}',slots[0].name),'generation count')
    gen=slots[0]
    exact_files(gen,[gen/k for k in ('COMMIT','receipt.json','state.pt','extra.json','tape.bin')])
    m,st,tape,extra=LOADER(folder,c,True)
    check=s.wire.receipt(m)
    require(checked(gen/'COMMIT')==sha(sha(pack(m)).encode('ascii'))and checked(gen/'receipt.json')==sha(pack(m))and
         checked(home/'sync/A'/(tag+'.json'))==sha(pack(check)) and
         m['weights']==check['weights']==b.initial_weights(st['net']),'unconfirmed evaluation')
    return once.key(folder,owner,m['weights'],panel)
def correct_request(p,request,reg,owner,panel):
    require(request==prepared(p,reg,owner,panel),'different actor owner or panel')
def frozen_tree(folder):
    return {name(p):vault.verify_file(p)for p in vault.tree(folder)}
def overlay(folder,files,additional):
    trusted={D/k for k in files}
    require(not trusted&additional,'overlap')
    exact_files(folder,trusted|additional)
    require(all(checked(D/k)==v for k,v in files.items()),'input changed')
def exact_files(base,expected):
    """Include all directories. Do not follow a link when looking for additional entries."""
    expect=set(expected)
    require(all(p.is_relative_to(base)for p in expect),'outside list')
    dirs={a for p in expect for a in p.parents if a.is_relative_to(base)}
    def walk(p):
        for f in vault.safe(p).iterdir():
            vault.safe(f)
            if f.is_dir():
                require(f in dirs,'unexpected folder '+name(f))
                walk(f)
            else:
                require(f in expect and f.stat().st_nlink==1 and f.is_file(),'unexpected file '+name(f))
                expect.remove(f)
    walk(base)
    require(not expect,'missing entries')
def old_files(a,base):
    return {D/k for k in a['snapshot']if (D/k).is_relative_to(base)}
def verify_input(initial):
    require(digest(r.ENTRY)==DRIVER and checked(TRIAL,DRY)==DRY and r.BASE.name==DRIVER[:10],'wrong dry run')
    a=r.verified(initial)
    t=read(TRIAL)
    require(t['vault']==r.VAULT and t['driver']==DRIVER and t['inventory']==r.INVENTORY and
            t['registered']==vault.REG and set(t['subjects'])==set(SEEDS),'prerequisite')
    exact_files(prior.BASE,old_files(a,prior.BASE))
    if initial:exact_files(R0,old_files(a,R0))
    return a
def command(n):
    v=prior.command(n)
    require(n in SEEDS and v[-3:]==[str(prior.ENTRY),'one',n],'old entry change')
    return [*v[:-3],str(ENTRY),'one',n]
def specification(a):
    rows={}
    for n in SEEDS:
        subject=a['subjects'][n];trial=read(TRIAL)['subjects'][n]
        series=r.boundaries(n,subject)
        require(trial['seed']==n and trial['boundary']==subject['pending']and
                [t['tag']for t in trial['restored']]==series and len(trial['negative'])==15 and
                trial['reused']==['low5'] and not trial['trained']and not trial['evaluations'],'trial subject')
        rows[n]=dict(trial=sha(pack(trial)),pending=subject['pending'],old_work=subject['work'],
                     confirmed=series,train=TAGS[len(series):],registration=subject['registration'],
                     previous=subject['low5']['release'],new_targets=worker.names(n)[1:])
    require(len(TAGS)==40 and [len(rows[n]['train'])for n in SEEDS]==[21,20],'scope')
    return dict(driver=digest(ENTRY),cases=check_cases(),prerequisites={name(r.ENTRY):DRIVER,name(TRIAL):DRY,
                name(vault.PLAN):r.INVENTORY,name(vault.OUT/'verified.json'):r.VAULT,
                name(prior.REG):vault.REG,name(prior.PLAN):r.OLD_PLAN},participants=rows,
                commands={n:command(n)for n in SEEDS},stages=b.STAGES,authority=runner.validate(),
                purpose='Resume two interrupted prefixes. Same contract, seed, CUDA and quota. Reuse earlier low5. No second evaluation.',
                evidence='Three transfers reconstructed on load. Fourth observed. Unknown partial work before the interruption excluded.')
def sealed(a):return checked(REG,sha(pack(specification(a))))
def checked_open(h):
    value=read(START)
    require(value==dict(registered=h,time=value['time'],seeds=list(SEEDS),command=BATCH)and
            checked(START)==sha(pack(value))and value['time']>=read(TRIAL)['completed'],'opening')
    return value
def previous_state(n,a):
    home=R0/n
    exact_files(home,old_files(a,home))
    require(all(digest(f)==a['snapshot'][name(f)] for f in old_files(a,home)),'preparation drift')
    gate.precheck(R0,int(n));no_command(KEY+n)
def vacant(a):
    for n in SEEDS:
        previous_state(n,a)
        r.previous(n,a['subjects'][n])
    for key in (MEASURE,BATCH):no_command(key)
    for p in (ct.BASE/'roots.json',worker.ic.BASE/'roots.json',worker.ic.BASE/'recovered/roots.json',seed.BASE/'roots.json'):
        require(not g.owner.present(p),'existing reports')
def register():
    a=verify_input(True)
    vacant(a)
    vault.safe(BASE,False)
    require(not BASE.exists(),'registration in use')
    print(name(BASE),once_only(REG,specification(a)),flush=True)
def stamp(h):return checked_open(h)['time'][:19].replace(':','-')
def log_path(n,h):return R0/(n+'-'+stamp(h)+'.log')
def check_roster(a,logs,h):
    ids=set();paths=set()
    require(set(logs)==set(SEEDS),'missing log')
    for n in SEEDS:
        old=r.first_log(n,a['subjects'][n])
        new=log_path(n,h)
        require(old.name<new.name and logs[n]==emit.identity(new,n),'wrong new log')
        for f in (old,new):
            x=emit.identity(f,n)
            ids.add((x['dev'],x['inode']));paths.add(f)
    require(len(ids)==len(paths)==4 and
        set(R0.iterdir())==paths|{R0/'registration.json',*[R0/n for n in SEEDS]},'missing or extra log')
def authorization(h,logs):
    return dict(opening=sha(pack(checked_open(h))),registered=h,commands=read(REG)['commands'],
                original=r.OLD_PLAN,logs=logs)
def load_plan(a,h,address):
    v=read(PLAN)
    require(checked(PLAN,address)==sha(pack(v))and v==authorization(h,v['logs']),'worker plan')
    check_roster(a,v['logs'],h)
    return v
def identity(n,address,cert):
    return dict(seed=n,authorized=address,stdout=cert,entry=digest(ENTRY),old=r.OLD_PLAN)
def barrier(h,address,plan):
    ready_rows={}
    for n in SEEDS:
        begin=checked(starting(n),sha(pack(identity(n,address,plan['logs'][n]))))
        doc=read(worker_ready(n));pid=doc['pid']
        require(type(pid)is int and pid>0 and doc==dict(pid=pid,seed=n,plan=address,opening=begin,dry=DRY)
                and checked(worker_ready(n))==sha(pack(doc)),'foreign worker')
        ready_rows[n]=dict(pid=pid,start=begin,confirmed=sha(pack(doc)))
    require(len({t['pid']for t in ready_rows.values()})==2,'duplicate worker')
    return dict(registered=h,plan=address,workers=ready_rows)
class Channel(emit.Channel):
    def __init__(self,n,cert,registration,owner,panel):
        require(LOADER is engine.load,'unrecognized loader')
        self.seed=n;self.certificate=cert;self.bound=False
        self.registration=registration
        self.owner=copy.deepcopy(owner)
        self.panel=copy.deepcopy(panel)
    def attach(self,context):
        require(not self.bound and context==ctx(self.seed,vault.REG),'wrong context')
        self.bound=True
        super().__init__(context,self.certificate,sys.stdout.buffer)
        require(self.floor==0,'nonempty child log')
        self.order=self.order[1:]
    def send(self,p,request,context):
        require(self.bound and len(self.done)<2 and name(p)==self.order[len(self.done)],'not one of the two remaining claims')
        require(context is self.ctx and p.parent.parent==R0/self.seed/'A','foreign context')
        rng=b.fingerprint(engine.globals_rng())
        correct_request(p,request,self.registration,self.owner,self.panel)
        require(b.fingerprint(engine.globals_rng())==rng,'checker changed RNG')
        return super().send(p,request,context)
def compare_resume(n,y,dry,chosen):
    require(y['seed']==n and not y['negative']and all(y[k]==dry[k]for k in ('boundary','evidence','restored','reused'))and
            y['transfers'][:3]==dry['transfers'] and len(y['transfers'])==4 and y['transfers'][3]['tag']==chosen+'5'and
            y['trained']==TAGS[r.LIMITS[n]:] and y['evaluations']==['normal5','B12'],'completion scope')
def dispatch(n,address):
    require(n in SEEDS,'subject')
    a=verify_input(False);h=sealed(a);plan=load_plan(a,h,address)
    cert=plan['logs'][n];active=D/cert['path']
    require(plan['commands'][n]==command(n)and Path(sys.argv[0])==ENTRY and
        sys.argv[1:]==['one',n,address] and emit.initial(active,n,sys.stdout.buffer)==cert,'child destination')
    begin=checked(starting(n),sha(pack(identity(n,address,cert))))
    previous_state(n,a)
    r.previous(n,a['subjects'][n],active)
    dry=read(TRIAL)['subjects'][n]
    require(not g.owner.present(GATE) and not g.owner.present(worker_ready(n)),'reentry')
    save(worker_ready(n),dict(pid=os.getpid(),seed=n,plan=address,opening=begin,dry=DRY))
    deadline=time.monotonic()+WAIT
    while not g.owner.present(GATE):
        require(time.monotonic()<deadline,'parent barrier timed out')
        time.sleep(.25)
    expected=barrier(h,address,plan)
    gate_key=checked(GATE,sha(pack(expected)))
    require(expected['workers'][n]['pid']==os.getpid()and load_plan(a,h,address)==plan,'ready address')
    previous_state(n,a)
    require(LOADER is b.load is engine.load,'replaced loader')
    stream=Channel(n,cert,a['subjects'][n]['registration'],seed.label('roots')[1],seed.panel())
    evidence=r.execute(n,a,active,stream)
    stream.finish()
    chosen=read(R0/n/'A/teacher.json')['chosen']
    compare_resume(n,evidence,dry,chosen)
    once_only(proof(n),dict(plan=address,gate=gate_key,seed=n,trial=DRY,done=digest(R0/n/'A/done.json'),
              source=['reconstructed']*3+['observed'],calls=evidence['transfers'],evidence=evidence))
def guarded_start(kernel,a,h):
    require(kernel is seed and h==sealed(a),'driver')
    b.setup()
    base,owner=seed.label('roots')
    _,reg,config=s.config('roots')
    require(base==R0 and config['seeds']==[96101,96102]and owner['registration']==reg,'signed scope')
    exact_files(R0,old_files(a,R0));vacant(a)
    exact_files(BASE,[REG,START])
    jobs={};codes={}
    with contextlib.ExitStack()as stack:
        logs={};handles={}
        for n in SEEDS:
            dest=log_path(n,h)
            require(not g.owner.present(dest),'past log')
            f=stack.enter_context(dest.open('xb'))
            handles[n]=f;logs[n]=emit.initial(dest,n,f)
        check_roster(a,logs,h)
        address=once_only(PLAN,authorization(h,logs))
        plan=load_plan(a,h,address)
        for n in SEEDS:once_only(starting(n),identity(n,address,logs[n]))
        for n in SEEDS:previous_state(n,a)
        try:
            for n in SEEDS:
                jobs[n]=subprocess.Popen([*command(n),address],stdout=handles[n],stderr=subprocess.STDOUT)
            deadline=time.monotonic()+WAIT
            while not all(g.owner.present(worker_ready(n))for n in SEEDS):
                require(time.monotonic()<deadline and all(j.poll()is None for j in jobs.values()),'startup failed')
                time.sleep(.25)
            exact_files(BASE,[REG,START,PLAN,*map(starting,SEEDS),*map(worker_ready,SEEDS)])
            exact_files(R0,old_files(a,R0)|{D/v['path'] for v in logs.values()})
            for n in SEEDS:
                previous_state(n,a)
                require(emit.initial(D/logs[n]['path'],n,handles[n])==logs[n],'unexpected stdout')
            require(load_plan(a,h,address)==plan and sealed(a)==h and all(j.poll()is None for j in jobs.values()),'barrier')
            require(not g.owner.present(GATE),'prior release')
            save(GATE,barrier(h,address,plan))
        finally:
            for n,job in jobs.items():codes[n]=job.wait()
            once_only(EXITS,dict(plan=address,launchers={n:j.pid for n,j in jobs.items()},codes=codes))
        require(codes=={n:0 for n in SEEDS},'child exits '+str(codes))
def validate_lines(data,tokens,owners,report):
    expected=[b'OWNER50 '+pack(owners[k])for k in tokens]+[b'INTENTS45 '+pack(report)]
    require(data.endswith(b'\n') and data.splitlines()[-1]==expected[-1] and
        [r for r in data.splitlines()if b'OWNER50'in r or b'INTENTS45'in r]==expected,'wrong order or terminal record')
def validate_snapshot(context,previous,live,snap):
    n=worker.seed_key(context)
    tokens=worker.names(n)
    require(set(tokens)==context['targets']and len(snap['records'])==1 and
            list(snap['owners'])==tokens and set(snap['sources'])=={name(previous),name(live)}and previous!=live and
            snap['where']=={tokens[0]:previous,tokens[1]:live,tokens[2]:live},'duplicate or missing assignment')
    path,item=snap['records'][0]
    require(path==live and item==dict(authority=context['authority'],key=context['key'],
            claims={tok:snap['owners'][tok]['claims'][tok] for tok in tokens[1:]}),'unexpected report')
    return item
def logs(context,a,plan):
    n=worker.seed_key(context)
    old=r.first_log(n,a['subjects'][n])
    fresh=D/plan['logs'][n]['path']
    require(plan['logs'][n]==emit.identity(fresh,n),'foreign stdout')
    snap=worker.read_all(context)
    item=validate_snapshot(context,old,fresh,snap)
    raw=fresh.read_bytes()
    first=raw.splitlines()[0].decode('ascii').split(' ')
    stamp=datetime.datetime.fromisoformat(first[0])
    require(stamp.isoformat()==first[0]and first[0].endswith('+00:00')and
            first[1:]==['A','ready',str(read(GATE)['workers'][n]['pid'])],'process identity')
    require(digest(old)==snap['sources'][name(old)]and sha(raw)==snap['sources'][name(fresh)],'changed log')
    validate_lines(raw,worker.names(n)[1:],snap['owners'],item)
    worker.ic.verify_external(context,snap['where'])
    require(worker.read_all(context)==snap,'unstable logs')
    return snap
def report_coverage(context,snap,claims):
    audit,restored=worker.ic.reconcile(context,snap['records'],claims)
    n=worker.seed_key(context)
    prev,*new=worker.names(n)
    missing=g.owner.witness(D/prev)
    require(restored==[(missing,snap['owners'][prev])]and audit['restored']=={name(missing):digest(missing)}
            and audit['reported']=={k:claims[k]for k in new}and audit['claims']==claims,'coverage of original claim')
    return audit
def full_files(home,proofs):
    base=home/'A'
    desired={home/'registration.json',proof(home.name),base/'B00.json',base/'teacher.json',base/'pools.json',base/'done.json'}
    for t in b.STAGES:
        desired.add(home/'sync/A'/(t+'.json'))
    for tag,obj in proofs.items():
        gen=D/obj['path']
        require(gen.parent==base/tag and re.fullmatch('gen-[a-f0-9]{32}',gen.name),'generation path')
        desired.add(base/tag/'contract.json')
        desired.update(gen/k for k in ('COMMIT','receipt.json','state.pt','extra.json','tape.bin'))
        if tag.startswith('adapt'):desired.add(base/tag/'decisions.json')
    for tok in worker.names(home.name):
        marker=D/tok
        desired.add(g.owner.witness(marker))
        desired.update(marker.parent/k for k in (g.owner.EARLY,'dev.json','score.json','dev-capsule.json','dev-published.json'))
    exact_files(home,desired)
def scope_proof(n,address,chosen):
    transfer=read(proof(n));evidence=transfer['evidence']
    compare_resume(n,evidence,read(TRIAL)['subjects'][n],chosen)
    require(transfer==dict(plan=address,gate=digest(GATE),seed=n,trial=DRY,done=digest(R0/n/'A/done.json'),
            source=['reconstructed']*3+['observed'],calls=evidence['transfers'],evidence=evidence),'transfer receipt')
    return transfer
def subject(n,a,address,plan):
    home=R0/n;d=home/'A';stamps=home/'sync/A';context=ctx(n,vault.REG)
    expected=identity(n,address,plan['logs'][n])
    start=checked(BASE/(n+'-start.json'),sha(pack(expected)))
    original=read(b.ROOT/'registration.json');base,owner=seed.label('roots')
    reg=home/'registration.json';entry=read(reg)
    s.check_subject(entry,original,int(n))
    require(base==R0 and entry==dict(original,seed=int(n),master=owner['registration'],roots=[int(n)]*2,
         base=entry['base'],comparison='independent subject, not a paired replicate',
         limits='B12 only. No reuse. Original quota and rule.',code={**original['code'],name(s.HERE):digest(s.HERE)}),'registration')
    regsha=checked(reg,sha(pack(entry)))
    snap=logs(context,a,plan)
    no_command(KEY+n)
    prior=g.preflight(once,context,context['targets'],signals(home,context['targets']),evidence=snap['owners'])
    require(set(prior)==context['targets']and all(not g.owner.present(g.booking(D/t))for t in prior),'targets or dual proof')
    published=ready.all_prior(context,prior,owner,seed.panel(),lambda p:read(stamps/(p.parent.name+'.json'))['weights'])
    coverage=report_coverage(context,snap,prior)
    releases={tok:ct.publication(tok,val)for tok,val in prior.items()}
    for t in prior:
        require(published[t]['start']==prior[t]and releases[t]['release']==sha(pack(published[t])),'publication')
    scores={key:read(d/(key+'5')/'score.json')for key in ('low','normal')}
    chosen=min(('normal','low'),key=lambda k:(-scores[k]['wins'],scores[k]['bumps']/scores[k]['steps']))
    election=dict(chosen=chosen,scores=scores)
    require(election==read(d/'teacher.json')==read(stamps/'elect.json'),'chosen teacher')
    require({p.name for p in stamps.iterdir()}=={k+'.json'for k in b.STAGES},'stamps')
    proofs={};ends={};parent='RANDOM';b00=read(d/'B00.json')
    transfer=scope_proof(n,address,chosen)
    require(transfer['plan']==address and transfer['done']==digest(d/'done.json')and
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
        # Both restored and new blocks have one accepted generation each.
        slots=list(dest.glob('gen-*'))
        require(len(slots)==1,'additional generation '+tag)
        slot=slots[0]
        c=read(dest/'contract.json')
        require(c['parent']==parent and c['branch']==tag and c['registration']==regsha and
                c['unit']=='commands'and c['budget']==(65536 if index<5 else 8192),'chain '+tag)
        if tag=='B01':require(c['initial']==b00['fresh']and c['start']['commands']==c['start']['updates']==0,'fresh student')
        continuity(tag,c,ends,chosen)
        m,st,tape,extra=b.load(dest,c)
        ends[tag]=end_of(st)
        checked_counts(derived_counts(c,st,tape),extra)
        result=s.wire.receipt(m)
        require(result==read(stamps/(tag+'.json'))and sha(tape)==m['tape']and digest(slot/'receipt.json')==sha(pack(m))and
                checked(slot/'COMMIT')==sha(sha(pack(m)).encode('ascii')),'confirmed state '+tag)
        require(extra['commands']>=c['budget']and extra['updates']>0 and
                all(m['end'][x]-c['start'][x]==extra[x]for x in ('commands','updates')),'work '+tag)
        require(len(st['adam']['state'])==10 and all(a0['step'].item()==m['end']['updates']for a0 in st['adam']['state'].values()),'clocks')
        for k in aggregate:aggregate[k]+=extra[k]
        for j,link in enumerate(transfer['calls']):
            if link['tag']!=tag:continue
            recheck(n,j,tag,st,link,read(d/DESTINATIONS[j]/'contract.json'))
        proofs[tag]=dict(contract=digest(dest/'contract.json'),path=name(slot),state=m['state'],receipt=result,
              record=digest(slot/'receipt.json'),commit=digest(slot/'COMMIT'),sync=digest(stamps/(tag+'.json')),
              work={k:extra[k]for k in aggregate})
        parent=m['semantic']
    require(len(proofs)==40 and read(d/'done.json')==dict(semantic=parent,dev=read(d/'B12/score.json'),
            inputs=sorted(name(f)for f in b.raw_inputs()),registration=regsha),'incomplete subject')
    startproof=seed.init.test(home,int(n),'A',owner['registration'])
    require(startproof['done']==digest(d/'done.json'),'seed proof')
    previous=a['subjects'][n]
    for k,item in previous['records'].items():
        require(item['proof']==proofs[k]['receipt']and item['path']==proofs[k]['path']and item['contract']==proofs[k]['contract'],'prior proof')
    actual={k:sum(proofs[t]['work'][k] for t in TAGS[r.LIMITS[n]:]) for k in ('commands','updates')}
    require(all(actual[k]+previous['work'][k]==aggregate[k]for k in actual),'previous effort')
    full_files(home,proofs)
    return dict(seed=n,registration=regsha,opened=start,log=snap['sources'],releases=releases,derived=startproof,
            original=previous['work'],resumed=actual,coverage=coverage,
            start=read(d/'S1/contract.json')['initial'],b00=b00,election=election,dev=read(d/'B12/score.json'),
            transfer=digest(proof(n)),done=digest(d/'done.json'),states=proofs,totals=aggregate)
def completed():
    a=verify_input(False);h=sealed(a);opening=checked_open(h);address=checked(PLAN);roster=load_plan(a,h,address)
    states=barrier(h,address,roster)
    gate_key=checked(GATE,sha(pack(states)))
    x=read(EXITS);ids=x['launchers']
    require(set(ids)==set(SEEDS)and len(set(ids.values()))==2 and all(type(v)is int and v>0 for v in ids.values()),'launchers')
    finish=checked(EXITS,sha(pack(dict(plan=address,launchers=ids,codes={n:0 for n in SEEDS}))))
    (p,command_record),=g.archived(dict(key=BATCH))
    require(command_record==dict(authority=runner.validate(),key=BATCH,claims={},started=command_record['started'],completed=command_record['completed'])and
            opening['time']<=command_record['started']<=command_record['completed']and p.read_bytes()==pack(command_record),'parent command')
    rows={n:subject(n,a,address,roster)for n in SEEDS}
    require(len({t['start']for t in rows.values()}|{read(b.ROOT/'A/S1/contract.json')['initial']})==3 and
            len({t['b00']['weights']for t in rows.values()}|{read(b.ROOT/'A/B00.json')['weights']})==3,'reused initialization')
    require(sealed(a)==h and roster==load_plan(a,h,address),'registration changed')
    require(all(vault.verify_file(D/k,v)==v for k,v in a['snapshot'].items()),'primary recordings changed')
    return dict(registration=h,opened=checked(START),roster=address,exit=finish,gate=gate_key,tree=frozen_tree(R0),
                command={name(p):digest(p)},subjects=rows,original=vault.REG,archive=r.VAULT,trial=DRY)
def compare():
    v=completed()
    return checked(FINISH,sha(pack(v)))
def run(h):
    a=verify_input(True)
    require(h==sealed(a),'wrong registration')
    exact_files(BASE,[REG])
    vacant(a)
    once_only(START,dict(registered=h,time=utc(),seeds=list(SEEDS),command=BATCH))
    with patch.object(runner,'guarded_roots',lambda m:guarded_start(m,a,h)):
        runner.invoke('seedguard112',['branch','roots'])
    result=completed()
    for n in SEEDS:gate.precheck(R0,int(n))
    exact_files(BASE,[REG,START,PLAN,GATE,EXITS,*map(starting,SEEDS),*map(worker_ready,SEEDS)])
    print(name(BASE),once_only(FINISH,result),flush=True)
CASES=X/'checks/resume-cases'/digest(ENTRY)[:10]/'verified.json'
def synthetic():
    require(checked(TRIAL,DRY)==DRY and checked(r.ENTRY,DRIVER)==DRIVER,'source')
    bad=[];good=[]
    def reject(k,fn,*args):
        try:fn(*args)
        except ValueError:bad.append(k)
        else:raise ValueError('accepted '+k)
    for n in SEEDS:
        old=R0/(n+'-mock1.log');new=R0/(n+'-mock2.log')
        tokens=worker.names(n);a,b1,c=tokens
        context=dict(key=KEY+n,authority='mock',targets=set(tokens))
        owners={k:dict(claims={k:sha(k.encode())})for k in tokens}
        rep=dict(authority='mock',key=context['key'],claims={k:owners[k]['claims'][k] for k in (b1,c)})
        temp=dict(sources={name(old):'old',name(new):'new'},owners=owners,records=[(new,rep)],where={a:old,b1:new,c:new})
        require(validate_snapshot(context,old,new,temp)==rep,'valid snapshot');good.append(n+'-roster')
        raw=[b'OWNER50 '+pack(owners[k])+b'\n'for k in (b1,c)]+[b'INTENTS45 '+pack(rep)+b'\n']
        validate_lines(b''.join(raw),[b1,c],owners,rep)
        good.append(n+'-lines')
        for k,w in [('duplicate',raw[:1]+raw),('extra-low5',[b'OWNER50 '+pack(owners[a])+b'\n']+raw),
                 ('extra-report',raw+raw[-1:]),('order',[raw[1],raw[0],raw[2]]),('missing',raw[:-1]),
                 ('truncated',[b''.join(raw)[:-1]]),('extra-after',raw+[b'next\n'])]:
            reject(n+'-'+k,validate_lines,b''.join(w),[b1,c],owners,rep)
        for k,v in [('wrong-log',dict(where={a:new,b1:new,c:new})),('extra-log',dict(sources={**temp['sources'],'extra':''})),
                ('wrong-reporter',dict(records=[(old,rep)])),('extra-command',dict(records=[(new,rep),(old,{})])),
                ('wrong-digest',dict(records=[(new,dict(rep,claims={b1:'bad',c:rep['claims'][c]}))])),
                ('wrong-seed',dict(records=[(new,dict(rep,key=KEY+next(t for t in SEEDS if t!=n)))])),
                ('restated',dict(records=[(new,dict(rep,claims={**rep['claims'],a:'bad'}))]))]:
            reject(n+'-'+k,validate_snapshot,context,old,new,dict(temp,**v))
        dry=read(TRIAL)['subjects'][n]
        test=dict(dry,transfers=dry['transfers']+[dict(tag='normal5')],negative=[],
                   trained=TAGS[r.LIMITS[n]:],evaluations=['normal5','B12'])
        compare_resume(n,test,dry,'normal');good.append(n+'-transfers')
        for k,v in [('changed-first',dict(transfers=[{},*test['transfers'][1:]])),
                ('changed-last',dict(transfers=[*dry['transfers'],dict(tag='low5')])),
                ('missing-state',dict(restored=test['restored'][:-1])),('repeat',dict(trained=['low5']+test['trained'])),
                ('repeated-eval',dict(evaluations=['low5','normal5','B12']))]:
            reject(n+'-'+k,compare_resume,n,dict(test,**v),dry,'normal')
    require(len(good)==6 and len(set(bad))==len(bad)==38,'fixture count')
    return dict(driver=digest(ENTRY),prerequisite=DRY,accepted=good,refused=bad,scope='In-memory command and resume comparisons only.')
def reference_point(n,tag,index,base):
    folder=base/tag
    x=index['bindings'][name(folder)]
    require(x['source']=='early'and x['side']==n and x['stage']==tag,'reference path')
    items=x['files'];gen,=[k for k in items if k!='contract.json']
    require(set(folder.glob('gen-*'))=={folder/gen} and re.fullmatch('gen-[0-9a-f]{32}',gen),'reference generation')
    vault.verify_file(folder/'contract.json',items['contract.json'])
    require(set(items[gen])=={'receipt.json','state.pt','extra.json','tape.bin','COMMIT'},'reference files')
    for k,h in items[gen].items():vault.verify_file(folder/gen/k,h)
    sync=b.ROOT/'sync'/n/(tag+'.json')
    vault.verify_file(sync,x['sync'])
    require(read(sync)==x['registered']['receipt'],'reference witness')
    return x['registered']
def reference_cases(n,a,index,failures):
    ref=n in ('A','B')
    if ref:
        base=b.ROOT/n
        reg=checked(b.ROOT/'registration.json','04a1505634fb5926c813918ebf52c359c9b2fbce0e84f2cb4206c2b74c751557')
        stages=TAGS
        pick=b.ROOT/'sync'/n/'elect.json';initial=pick.with_name('B00.json')
        checked(pick,'61b2e5abaf1a0a246dc420d01745f42ec968d5290bc61d00efc567d454fb0256')
        checked(initial,'9e850a0b76640a9a8e69007d18e13f0f8f2c54855920943987a9b037296dad83')
        chosen=read(pick)['chosen']
    else:
        require(n in SEEDS,'subject')
        base=R0/n/'A'
        reg=a['subjects'][n]['registration']
        stages=r.boundaries(n,a['subjects'][n])
        chosen=None
    parent='RANDOM';ends={};result={}
    for tag in stages:
        dest=base/tag
        if ref:
            signed=reference_point(n,tag,index,base)
        else:
            row=a['subjects'][n]['records'][tag]
            signed=dict(parent=row['parent'],budget=row['budget'],receipt=row['proof'])
            require(set(dest.glob('gen-*'))=={D/row['path']}and checked(dest/'contract.json')==row['contract'],'prefix path')
        if tag=='normal1':parent=result['Lambda6']['key']
        if tag=='adapt1':parent=result[chosen+'5']['key']
        c=read(dest/'contract.json')
        if tag=='B01':
            require(read(initial)['teacher']==parent and read(initial)['fresh']==c['initial'],'B00')
            parent=digest(initial)
        require(c['parent']==parent==signed['parent'] and c['registration']==reg and c['branch']==tag and
              c['budget']==signed['budget']==(65536 if tag in TAGS[:5]else 8192),'reference contract')
        source=continuity(tag,c,ends,chosen)
        if tag=='S2':
            expect_failure(failures,n+'-start',continuity,'clock mismatch S2',tag,dict(c,start={}),ends,chosen)
            expect_failure(failures,n+'-initial',continuity,'live mismatch S2',tag,dict(c,initial='f'*64),ends,chosen)
        m,st,tape,extra=LOADER(dest,c,True)
        require(s.wire.receipt(m)==signed['receipt'],'stored proof')
        observed=derived_counts(c,st,tape)
        checked_counts(observed,extra)
        if tag=='low5':
            for key in observed:
                changed=dict(extra);changed[key]+=1
                expect_failure(failures,n+'-'+key,checked_counts,'tape counters',observed,changed)
        parent=m['semantic']
        ends[tag]=end_of(st)
        result[tag]=dict(key=parent,counts=observed,source=source,start=c['initial'],live=ends[tag]['live'])
    return result
def expect_failure(failures,label,fn,reason,*args):
    try:fn(*args)
    except ValueError as ex:
        require(str(ex)==reason,'unexpected refusal '+label+' '+str(ex))
        failures.append(label)
    else:raise ValueError('accepted '+label)
def mock_channel(n,req,owner,panel,registration):
    key,token,other=worker.names(n)
    low=D/key
    ch=Channel(n,{},registration,owner,panel)
    ch.ctx=dict(guard='mock',authority='synthetic',key=KEY+n,targets={key,token,other})
    ch.bound=True;ch.done=[];ch.order=[key,other]
    ch.raw=io.BytesIO()
    ch.check=ch.sync=ch.raw.tell
    # low5 stands for the saved generation only here. No request goes to an evaluator.
    ch.send(low,req,ch.ctx)
    raw=ch.raw.getvalue()
    require(raw==b'OWNER50 '+pack(g.owner.document(low,req,ch.ctx))+b'\n'and ch.done==[key],'artificial request')
    return sha(raw)
def fixtures():
    require(not CASES.parent.exists()and LOADER is b.load is engine.load,'isolation')
    require(checked(PREVIOUS_DRIVER)==PREVIOUS_DRIVER.parent.name and checked(PREVIOUS_CASES)==PREVIOUS_SHA,'previous trial')
    vault.verify_file(BASE_INVENTORY,PROVEN)
    index=read(BASE_INVENTORY)
    a=read(vault.PLAN)
    require(vault.verify_vault(r.INVENTORY,'audit',r.COPY)==r.VAULT and vault.initial()==a['snapshot'],'old evidence')
    bad=[];states={};receipts={}
    for n in ('A','B',*SEEDS):
        states[n]=reference_cases(n,a,index,bad)
    owner=dict(cohort=checked(seed.BASE/'registration.json'),protocol='roots',registration=checked(R0/'registration.json'))
    panel=seed.panel()
    for n in SEEDS:
        reg=a['subjects'][n]['registration']
        marker=D/a['subjects'][n]['low5']['marker']
        require(marker==D/worker.names(n)[0]and checked(marker)==a['subjects'][n]['low5']['release']['start'],'old low5')
        good=read(marker)
        with patch.object(b,'load',side_effect=AssertionError('wrong loader')):
            receipts[n]=mock_channel(n,good,owner,panel,reg)
            for k in ('owner','weights','panel'):
                changed=copy.deepcopy(good);changed[k]='0'*64 if k!='owner'else dict(owner,protocol='other')
                expect_failure(bad,n+'-'+k,mock_channel,'different actor owner or panel',n,changed,owner,panel,reg)
    trial=CASES.parent/'mock'
    f=trial/'one.json';new=trial/'two.json'
    require(not trial.exists(),'test files')
    save(f,dict(test=1));original=frozen_tree(trial);exact_files(trial,{f})
    save(new,dict(test=2))
    expect_failure(bad,'unexpected addition',exact_files,'unexpected file '+name(new),trial,{f})
    overlay(trial,original,{new})
    expect_failure(bad,'changed signature',overlay,'input changed',trial,{name(f):'0'*64},{new})
    require(len(bad)==len(set(bad))==44 and vault.initial()==a['snapshot'],'test outcome or drift')
    return dict(control=synthetic(),previous=PREVIOUS_SHA,old_lines=BEFORE,index=PROVEN,inventory=r.INVENTORY,
                records=states,refusals=bad,simulated=receipts,overlay=frozen_tree(trial))
def check_cases():
    v=read(CASES)
    require(v['control']==synthetic() and v['previous']==PREVIOUS_SHA and v['old_lines']==BEFORE and v['index']==PROVEN and
        v['inventory']==r.INVENTORY and v['overlay']==frozen_tree(CASES.parent/'mock') and set(v['simulated'])==set(SEEDS)
        and len(v['refusals'])==len(set(v['refusals']))==44 and
        {k:len(t) for k,t in v['records'].items()}==dict(A=40,B=40,**r.LIMITS),'resume fixtures')
    return checked(CASES,sha(pack(v)))
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['cases']:
        require(not CASES.parent.exists(),'previous checks')
        print(name(CASES),once_only(CASES,fixtures()),flush=True)
    elif args==['register']:register()
    elif len(args)==2 and args[0]=='run'and re.fullmatch('[a-f0-9]{64}',args[1]):run(args[1])
    elif args==['verify']:print(name(BASE),compare(),flush=True)
    elif len(args)==3 and args[0]=='one'and re.fullmatch('[a-f0-9]{64}',args[2]):dispatch(*args[1:])
    else:raise ValueError('unregistered command')
