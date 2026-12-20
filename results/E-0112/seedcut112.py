"""M-04 supplemental independent check, not a M1: from each subject's own B12 test two original necessary conditions.
D25 and R2 are sibling launches with fixed historical budgets and seeds. No historical learning material for the subjects.
Only check is permitted prior to the VH-01 seal. Register before starting the independent roots.
"""
from scope112 import *
import spread112 as cohort,sources112 as driver,stream112 as stream,coverage112 as coverage
import subprocess,collections
from unittest.mock import patch
ENTRY=Path(__file__)
OUT=X/'checks/seed-boundaries'/digest(ENTRY)[:10]
ID_FILE=X/'checks/training-ids.json'
HEAD=driver.HEAD
FIRST=driver.D25
SECOND=coverage.R2
MODELS=[FIRST,SECOND]
ENDPOINTS=[65536,131072]
TAG=FIRST+'-131072'
def programs():
    h=read(HEAD/'registration.json')
    for k,v in h['source'].items():
        if k.endswith('.py'):require(digest(D/k)==v,'head module '+k)
    a=h['spec'];require(a['order'][:2]==MODELS and a['dev']==[TAG],'design')
    # The donor is the second release. Later releases serve other branches and never initialize D25.
    require([x['budget']for x in a['programs'][FIRST]]==[65536,131072,262144,524288],'parent ledger')
    plans={FIRST:a['programs'][FIRST][:2],SECOND:a['programs'][SECOND]}
    for k in MODELS:
        expected=ENDPOINTS if k==FIRST else list(range(65536,720897,65536))
        require([x['budget']for x in plans[k]]==expected and all(
                (d['seed'],d['origin'],d['group'],d['method'])==(95002,'grpo',4,'grpo') and
                not driver.actual_selector(d) for d in plans[k]),'program')
    return dict(programs=plans,dev=[],order=MODELS)
def derived(root,seed,master=None):
    reg=read(root/'registration.json');h=digest(root/'registration.json')
    require(reg['seed']==seed and (master is None or reg['master']==master),'seed origin')
    p=root/'A';b=read(p/'B00.json');prev=digest(p/'B00.json')
    require(b['schedule']==digest(p/'pools.json')and b==read(root/'sync/A/B00.json'),'pools')
    for t in range(1,13):
        case='B%02d'%t
        folder=p/case
        contract=read(folder/'contract.json')
        m,state,_,_=driver.load(folder,contract)
        require(contract['parent']==prev and contract['registration']==h and contract['budget']==8192 and
            driver.receipt(m)==read(root/'sync/A'/(case+'.json')),'root dependency '+case)
        prev=m['semantic']
    require(read(p/'done.json')['semantic']==prev,'terminal')
    base,rejected=driver.first_pools(read(p/'pools.json'))
    require(all(base[str(i)] for i in range(1,7))and base['short'],'empty schedule')
    t=read(ID_FILE);fam=driver.make_frontier(set(t['native']))
    require(sha(pack(fam))==t['front']and driver.retry_set(fam)==t['retry'],'frontier')
    maps=dict(base=base,family=fam,retry=t['retry'],rejected=rejected,extra={})
    detail=dict(seed=seed,registration=h,subject=digest(p/'done.json'),B00=b,B12=driver.receipt(m),
        keys={k:sha(pack(v)) for k,v in maps.items() if k!='extra'},counts={k:len(v)for k,v in base.items()})
    return maps,{'grpo':(prev,state['net'])},detail
def check():
    driver.torch.set_num_threads(1)
    p=programs();maps,d,meta=derived(X/'early',95002)
    expect=read(X/'layout/verified.json')['detail']['keys'];tasks={}
    require(all(h==expect[k] for k,h in meta['keys'].items()),'historical pair input control')
    for code in MODELS:
        regs=p['programs'][code];q,items=driver.configure(regs[0],maps,None)
        h=sha(pack(items));m=d['grpo'][0]
        for rule in regs:
            tag=driver.tag(code,rule['budget'])
            t=read(HEAD/'A'/tag/'contract.json')
            require(t['tasks']==h and t['parent']==m and t['config']==rule,'program control '+tag)
            m=read(HEAD/'sync/A'/(tag+'.json'))['key']
        tasks[code]=h
    save(OUT/'control.json',dict(code=digest(ENTRY),original=digest(HEAD/'registration.json'),subjects=meta,inputs=tasks,
          condition='Only verify data reconstruction, code and historical parent transitions. No new sample or score.'))
    print(name(OUT),'layout matches, two gates, 13 transitions')
def register():
    home,master,s=cohort.config('roots')
    require(not any((home/str(k)).exists() for k in s['seeds']),'register before subjects')
    require((OUT/'control.json').exists()and read(OUT/'control.json')['code']==digest(ENTRY),'control')
    archive=read(HEAD/'registration.json')
    src=[D/k for k in archive['source']if k.endswith('.py')]+[ENTRY,Path(cohort.__file__),Path(coverage.__file__),OUT/'control.json',HEAD/'registration.json',
        home/'registration.json',ID_FILE,*driver.raw_inputs()]
    spec=dict(vh=cohort.ready(),master=master,device=s['device'],seeds=s['seeds'],program=programs(),measure=ENDPOINTS,
        cv='fixed score D25 at 131072; retrospective max among B01..B12 and the two D25 boundaries, earliest tie; E-0018 greedy, preserve every failure.',
        gates='Report B12 endpoint pilot on 110 and number of native first quartets on R2 ending at 720896, no replacement and no continuation. Failure of either precludes literal execution. Passing both is not sufficient.',
        limit='Supplement to B12 and M1 sensitivity. Two original GRPO branches from B12 with no inheritance from D25 to R2. No reward or schedule tuning.')
    reg=driver.pin(OUT,spec,src)
    print(name(OUT),reg,s['seeds'])
def config():
    reg=read(OUT/'registration.json');s=reg['spec'];home,master,r=cohort.config('roots')
    require(s['master']==master and s['vh']==cohort.ready()and s['device']==r['device']and s['seeds']==r['seeds']and
            s['program']==programs()and all(digest(D/k)==v for k,v in reg['source'].items()),'registration')
    return home,digest(OUT/'registration.json'),s
def attach(root,seed,master):
    own=root/str(seed)
    frozen=read(root/'frozen.json')
    require(frozen['master']==master and frozen['proof'][str(seed)]==digest(own/'A/done.json'),'own endpoint')
    return own
def subject(seed):
    driver.setup()
    home,reg,s=config();require(seed in s['seeds'],'unregistered seed')
    parent=attach(home,seed,s['master'])
    root=OUT/str(seed)
    def restricted(event,args):
        if event not in ('open','os.listdir','os.scandir')or not isinstance(args[0],(str,bytes)):return
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if not p.is_relative_to(R) or p.is_relative_to(root) or p.suffix.lower()in ('.py','.pyc','.dll','.pyd'):return
        if event=='open'and args[2]&(os.O_WRONLY|os.O_TRUNC|os.O_CREAT|os.O_RDWR):raise PermissionError(p)
        if p in shared or p.is_relative_to(parent/'A') or p.is_relative_to(parent/'sync/A'):
            if event=='open':opened.add(name(p))
            return
        raise PermissionError(p)
    shared=set(driver.raw_inputs()+[ID_FILE,parent/'registration.json'])
    opened=set();sys.addaudithook(restricted)
    maps,donors,desc=derived(parent,seed,s['master'])
    entry=save(root/'registration.json',dict(master=reg,basis=desc,program=s['program']))
    def record(dest,arm,k,v):
        require(dest==root and arm=='A','single arm')
        save(root/'sync/A'/(k+'.json'),v)
    driver.custom_recent()
    outputs={}
    with patch.object(stream,'wait_peer',record),patch.object(driver,'wait_peer',record):
        for model in MODELS:
            outputs[model]=driver.execute(root,'A',entry,s['program'],maps,donors,None,model)
    save(root/'done.json',dict(registration=entry,outputs=outputs,reads=save(root/'reads.json',sorted(opened))))
def subjects():
    driver.setup();_,reg,s=config()
    require(len(s['seeds'])==2,'one pair')
    ps=[]
    for seed in s['seeds']:
        log=OUT/(str(seed)+'-'+utc()[:19].replace(':','-')+'.log')
        with log.open('xb')as f:ps.append(subprocess.Popen([sys.executable,'-B','-u','-X','utf8',str(ENTRY),'one',str(seed)],stdout=f,stderr=subprocess.STDOUT))
    rc=[p.wait()for p in ps]
    require(not any(rc),str(rc))
    save(OUT/'frozen.json',dict(master=reg,outputs={str(k):digest(OUT/str(k)/'done.json')for k in s['seeds']}))
def validate():
    driver.setup();home,reg,s=config();proof=read(OUT/'frozen.json')
    require(proof['master']==reg,'cohort')
    panel=cohort.dev.panel();base=[f'B{i:02}'for i in range(1,13)]
    stages=base+['D25-65536','D25-131072']
    detours=sorted(i for i,q in panel.items()if q.skill=='detour')
    report={};final=[];best=[]
    for seed in s['seeds']:
        prior=attach(home,seed,s['master'])
        root=OUT/str(seed)
        done=read(root/'done.json')
        require(proof['outputs'][str(seed)]==digest(root/'done.json')and done['registration']==digest(root/'registration.json') and
                done['reads']==digest(root/'reads.json'),'complete')
        source=read(root/'registration.json')['basis']
        trace=read(prior/'observed.json')
        require(trace['master']==s['master']and trace['scores']['B12']['weights']==source['B12']['weights'],'origin')
        observed={k:trace['scores'][k] for k in base}
        require(all(digest(D/v['file'])==v['tape']for v in observed.values()),'earlier panel')
        work={}
        for code in MODELS:
            before=source['B12']['key'];last=b'';work[code]=[]
            for config_,item in zip(s['program']['programs'][code],done['outputs'][code],strict=True):
                n=config_['budget'];token=driver.tag(code,n);folder=root/'A'/token
                t=read(folder/'contract.json')
                meta,state,tape,stats=driver.obtain(folder,t)
                require(t['parent']==before and t['registration']==done['registration'] and t['config']==config_ and
                        tape.startswith(last) and driver.receipt(meta)==read(root/'sync/A'/(token+'.json'))and
                        item['key']==meta['semantic'] and item['commands']==meta['end']['commands']>=n,'prefix')
                before=meta['semantic'];last=tape
                rows=[json.loads(r)for r in tape.splitlines()]
                require(rows[-2]['commands']<n<=rows[-1]['commands'],'overshoot')
                if code==FIRST:
                    dest=root/('D25-'+str(n));stats=driver.action_dev(cohort.terminal.act.cuda_policy(state['net']),dest)
                    require(stats['weights']==meta['weights']and stats['tape']==digest(dest/'dev.json'),'dev')
                    observed['D25-'+str(n)]=cohort.scan(panel,dest/'dev.json',stats['weights'])
                else:
                    keys=read(ID_FILE)['native'];cov=coverage.trace(rows,keys);item['covered']=cov['count']
                    item['coverage']=save(root/'coverage'/(str(n)+'.json'),cov)
                work[code].append(item)
        pilot=trace['record']['pilot']['gate'];coverage_count=work[SECOND][-1]['covered']
        record=dict(budgets=work,endpoint=pilot,coverage=coverage_count,both=bool(pilot['gate']and coverage_count==960))
        cohort.finish(root,reg,dict(checkpoints=stages,endpoint=stages[-1]),observed,record)
        out=read(root/'observed.json')
        report[str(seed)]=dict(observed=digest(root/'observed.json'),end=observed[stages[-1]]['wins'],best=out['best'],difference=out['optimism'],
                endpoint=pilot,coverage=coverage_count,both=record['both'])
        final.append(observed[stages[-1]]);best.append(observed[out['best']])
    data=dict(registration=reg,terminal=cohort.distribution(final,detours),maximum=cohort.distribution(best,detours),
              records=report,description=s['limit'],both=sum(int(x['both'])for x in report.values()))
    save(OUT/'verified.json',data);print(name(OUT),report)
if __name__=='__main__':
    option=sys.argv[1]
    if option=='one':subject(int(sys.argv[2]))
    elif option=='register':driver.setup();register()
    else:{'check':check,'subjects':subjects,'verify':validate}[option]()
