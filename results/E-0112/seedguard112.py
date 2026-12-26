"""M-04/M-42. Guard dispatch only. The original seed subjects, updates, curriculum and selection remain unchanged."""
from scope112 import *
import cutlist112
import spread112 as s,seedcut112 as cut,once112 as safe,oncechecks112 as tests,initverify112 as init
import seedload112 as loaders
import subprocess
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/dispersion-safety'/digest(ENTRY)[:10]
def checks():
    proof=tests.BASE/'verified.json';record=read(proof)
    require(record['fix']==digest(safe.ENTRY)and record['test']==digest(tests.ENTRY)and
        len(record['results']['rejected'])==13,'fault tests')
    require(safe.EVAL is s.early.action_dev is cut.driver.action_dev,'different evaluator')
    files=[ENTRY,tests.ENTRY,proof,safe.ENTRY,s.HERE,cut.ENTRY,init.ENTRY,Path(cutlist112.__file__),Path(s.early.__file__),
           X/'scope112.py',s.dev.DEV]
    transfer=loaders.BASE/'verified.json';bank=read(transfer)
    require(len(bank['cases'])==6 and len(bank['refused'])==8 and
        bank['code']=={name(f):digest(f) for f in loaders.components()},'transfer control')
    files+=[transfer,*loaders.components(),X/'seedledger112.py']
    for f in (read(s.early.ROOT/'registration.json')['data']):
        require(permitted(D/f)and not cutlist112.forbidden(D/f),'scope')
    return {name(p):digest(p) for p in files}
def panel():
    v=s.early.course.assess_rows('dev')
    require(sha(pack(v))=='7eb7b506e856f0eb104297852eecc62a194ca918de581564b082fc6441e5e029','panel change')
    return v
def register():
    s.early.setup()
    seeds1=range(96001,96021);seeds2=[96101,96102];archive=X/'checks/fresh-states'/digest(X/'freshcopy112.py')[:10]/'M1.json'
    require(read(archive)['level']=='M1'and len(read(archive)['files'])==read(archive)['count'],'archive')
    order=[s.data('local'),s.data('roots'),cut.OUT]
    if any((p/'registration.json').exists()for p in order):
        require((BASE/'plan.json').exists() and not (BASE/'registration.json').exists()and
            not any((s.data('roots')/str(k)).exists()for k in seeds2) and
            not any((s.data('local')/k).exists()for k in ('archive','rebuilt')),'nonempty series')
    spec=dict(sources=checks(),dev=sha(pack(panel())),vh=s.ready(),backup=digest(archive),local=list(seeds1),roots=seeds2,
              action='one transactional evaluation at each new boundary; use prior verified E50 and B12 ledgers')
    save(BASE/'plan.json',spec)
    s.register('local',list(seeds1));s.register('roots',seeds2);cut.register()
    print(name(BASE),save(BASE/'registration.json',dict(plan=digest(BASE/'plan.json'),
          participants={name(p):digest(p/'registration.json')for p in order})),flush=True)
def master():
    t=read(BASE/'registration.json');m=read(BASE/'plan.json')
    require(t['plan']==digest(BASE/'plan.json')and m['sources']==checks()and m['dev']==sha(pack(panel()))and m['vh']==s.ready(),'cohort changed')
    require(set(t['participants'])=={name(s.data('local')),name(s.data('roots')),name(cut.OUT)}and
        all(digest(D/n/'registration.json')==h for n,h in t['participants'].items()),'participant')
    return digest(BASE/'registration.json')
def label(group):
    root,reg=({'local':(s.data('local'),'local'),'roots':(s.data('roots'),'roots'),'cut':(cut.OUT,'cut')})[group]
    return root,dict(cohort=master(),protocol=reg,registration=digest(root/'registration.json'))
def branch(group):
    s.early.setup()
    p,owner=label(group)
    require(group in ('roots','cut'),'task')
    if group=='cut':_,h,spec=cut.config()
    else:_,h,spec=s.config(group)
    require(spec['seeds']==[96101,96102]and owner['registration']==h,'locked seeds')
    jobs={}
    for seed in spec['seeds']:
        log=p/(str(seed)+'-'+utc()[:19].replace(':','-')+'.log')
        cmd=[sys.executable,'-B','-u','-X','utf8',str(ENTRY),'one',group,str(seed)]
        with log.open('xb')as f:jobs[seed]=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
    rc={n:t.wait()for n,t in jobs.items()}
    require(not any(rc.values()),str(rc))
    if group=='cut':
        save(cut.OUT/'frozen.json',dict(master=h,outputs={str(k):digest(cut.OUT/str(k)/'done.json')for k in spec['seeds']}))
    print('completed',group,rc,flush=True)
def dispatch(task,group,seed):
    s.early.setup()
    p,owner=label(group)
    require((task,group)in {('one','roots'),('one','cut'),('measure','local'),('measure','roots'),('measure','cut')},'task')
    if task=='one':
        require(seed in (96101,96102),'seed')
        p=p/str(seed)
    guard=safe.make(owner,p)
    with loaders.install(),patch.object(s.early,'action_dev',guard),patch.object(cut.driver,'action_dev',guard):
        if task=='one':
            if group=='roots':s.new_teacher(seed)
            else:cut.subject(seed)
        elif group=='local':s.local_train();s.local_score();s.summary('local')
        elif group=='roots':s.roots_score();s.summary('roots')
        else:cut.validate()
def validate(group):
    s.early.setup();p,owner=label(group)
    tasks=panel();arena=s.dev.panel();index={};teachers={}
    plan=read(p/'registration.json')['spec']
    def inspect(dest,w,sample=None):
        value=safe.key(dest,owner,w,tasks)
        z=safe.verify(dest,value)
        obs=s.scan(arena,dest/'dev.json',w)
        require(z['wins']==obs['wins']and obs['weights']==w and (sample is None or obs==sample),'physical result')
        index[name(dest)]=dict(marker=digest(dest/'dev-published.json'),score=z)
        return z
    for subject in plan['seeds']:
        q=p/str(subject)
        if group=='local':
            for j in ('archive','rebuilt'):
                b=p/j/str(subject)
                v=read(b/'observed.json')['scores']['M1']
                h=read(b/'frozen.json')['proof']
                require(h==read(b/'receipt.json')and h['weights']==v['weights'],'frozen local')
                inspect(b,h['weights'],v)
        elif group=='roots':
            observed=read(q/'observed.json')['scores']
            scores={}
            for t in ['low5','normal5',*plan['checkpoints']]:
                dest=q/'A'/t;sig=read(q/'sync/A'/(t+'.json'))
                score=inspect(dest,sig['weights'],observed.get(t))
                if not t.startswith('B'):scores[t[:-1]]=score
            chosen=min(('normal','low'),key=lambda a:(-scores[a]['wins'],scores[a]['bumps']/scores[a]['steps']))
            require(read(q/'A/teacher.json')==read(q/'sync/A/elect.json')==dict(scores=scores,chosen=chosen),'election changed')
            teachers[str(subject)]=chosen
        else:
            data=read(q/'observed.json')['scores']
            before=read(s.data('roots')/str(subject)/'observed.json')['scores']
            require(all(data[n]==z for n,z in before.items()),'unnecessary replacement')
            for n in cut.ENDPOINTS:
                t='D25-'+str(n)
                sig=read(q/'sync/A'/(cut.driver.tag(cut.FIRST,n)+'.json'))
                inspect(q/t,sig['weights'],data[t])
    require(len(index)==dict(roots=28,local=40,cut=4)[group],'evaluation count')
    doc=dict(master=owner,measurements=index,teachers=teachers,summary=digest(p/'verified.json'))
    print(name(BASE),group,save(BASE/(group+'.json'),doc),len(index),teachers)
def smoke():
    print(name(BASE),sha(pack(checks())),len(panel()))
    with loaders.install():
        require(s.early.apply is loaders.checked,'wrong early launcher')
    for t in ('low5','normal5','B12'):
        root=s.early.ROOT/'A'/t
        score=read(root/'score.json')
        require(score==safe.metrics(read(root/'dev.json'),score['weights']),'metrics changed')
    print('3 original ledgers agree',flush=True)
if __name__=='__main__':
    mode,*args=sys.argv[1:]
    if mode=='smoke':smoke()
    elif mode=='register':register()
    elif mode=='branch':branch(*args)
    elif mode=='one':dispatch('one',args[0],int(args[1]))
    elif mode=='measure':dispatch('measure',args[0],None)
    elif mode=='verify':validate(*args)
    else:raise ValueError(mode)
