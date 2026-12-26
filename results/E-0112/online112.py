"""Traceable GRPO and group ablations. The archive is used solely in explicitly marked local controls."""
from early112 import *
import ast,math,csv
from types import SimpleNamespace
from collections import defaultdict,Counter
sys.path.insert(0,str(F))
import objectives
V=e(110)/'archive-v1/registered'
def registered(file,defs,ns):
    path=V/file
    if not path.is_file():path=F/file
    names=set(defs.split())
    nodes=[n for n in ast.parse(path.read_text('utf-8-sig')).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    require({n.name for n in nodes}==names,file)
    exec(compile(ast.Module(nodes,[]),str(path),'exec'),ns)
def basic():
    ns=dict(torch=torch,course=course,random=random,defaultdict=defaultdict,update=objectives.update,batch=batch,
        logps=objectives.logps,token_loss=objectives.token_loss,WIDTH=16,tensors=course.trainer.tensors,encode=observation,
        SEED=95002,PolicyLearner=PolicyLearner,CFG=dict(method='grpo',lr=.0001,batch=48,epsilon=[.15,.15]),
        HERE=F,read=read,digest=digest)
    registered('protocol.py','Schedule',ns)
    registered('night.py','collect',ns)
    registered('pooled_groups.py','partition fit_pooled',ns)
    return ns
def qstate(q):
    fields=vars(q).copy()
    for k,obj in vars(q).items():
        if isinstance(obj,random.Random):fields[k]=obj.getstate()
    fields['rng']={k:v.getstate() for k,v in q.rng.items()}
    fields['weak']=sorted(q.weak)
    return fields
def scheduler(ns,pools,cfg,retry):
    qns=dict(Schedule=ns['Schedule'],random=random,defaultdict=defaultdict,OUT=retry,read=read,digest=digest)
    registered('retry_course.py','RetrySchedule',qns)
    q=qns['RetrySchedule'](pools,cfg['seed']);q.begin_block(cfg)
    return q
def restrict(net,cols):
    ns=dict(torch=torch,COLUMNS=cols)
    registered('service_window_training.py','limit',ns)
    return ns['limit'](net)
def initialize(state,seed,lr):
    l=model('grpo',lr)
    if state is not None:l.net.load_state_dict(state,strict=True)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    l.rng.seed(seed+1)
    require(not l.optim.state and l.updates==l.commands==0,'fresh')
    return l
def run_groups(l,ns,q,rows,cfg,trace,limit=None):
    k=cfg['method'];width=cfg['group'];n=cfg.get('starts_per_batch',1);budget=cfg['budget']
    tape=[];h={};fit=ns['fit_pooled'];log=[]
    while (l.commands<budget if limit is None else q.i<limit):
        require_strict(torch)
        paths=[];advantages=[];chunk=[]
        while len(chunk)<n and (l.commands<budget if limit is None else q.i<limit):
            task,kind=q.next()
            paths0,rs=ns['collect'](l,rows[task],width)
            rewards=[r['actual_return'] for r in rs];wins=sum(r['success'] for r in rs)
            if wins!=width:q.weak.add(task)
            l.commands+=sum(map(len,paths0))
            yes=objectives.accepted(k,rs)
            a=objectives.advantages(rewards,k,task,h) if yes else []
            if yes:paths.extend(paths0);advantages.extend(a)
            item=dict(group=q.i,task=task,kind=kind,wins=wins,varying=min(rewards)!=max(rewards),accepted=yes,
                commands=l.commands,updates=l.updates,mean_loss=None,clip_fraction=None,max_grad=0.,rides=rs)
            if trace:item['advantage']=a
            chunk.append(item)
        if paths:
            start=l.updates
            stats=fit(l,paths,advantages,k)
            require(l.updates-start==len(stats)==2*len(chunk),'budget')
            chunk[-1].update(updates=l.updates,mean_loss=sum(s[0] for s in stats)/len(stats),
                clip_fraction=sum(s[1] for s in stats)/len(stats),max_grad=max(s[2] for s in stats),
                fit=dict(groups=len(chunk),norms=[s[2] for s in stats],nonzero_advantages=sum(a!=0 for a in advantages)))
        tape.extend(chunk)
    return tape,h
def snapshot(l,q,h):
    r=np.random.get_state()
    return dict(net=l.net.state_dict(),adam=l.optim.state_dict(),queue=qstate(q),history=h,
        counters=dict(groups=q.i,commands=l.commands,updates=l.updates),
        rng=dict(python=random.getstate(),shuffle=l.rng.getstate(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),
                 numpy=(r[0],r[1].tolist(),*r[2:])))
def checked_index():
    d=read(X/'dependencies.json')['main']
    return {t:D/z['path'] for t,z in d.items()}
def archival(key):
    path=checked_index()[key]
    require(digest(path)==read(X/'dependencies.json')['main'][key]['weight'],key)
    return torch.load(path,weights_only=True,map_location='cpu')['state']
def dev_group():
    file=F/'service-diagnosis-dev-20261215/required-dev.csv'
    require(digest(file)==read(e(110)/'paired/aligned/M1.json')['labels'],'labels')
    labels={v['Карта dev']:v['Условие'] for v in csv.DictReader(file.read_text('utf-8-sig').splitlines(),delimiter=';') if v['Модель']=='M1'}
    require(Counter(labels.values())=={'on_path':77,'detour':8},'dev split')
    return labels
def compare(left,right):
    labels=dev_group();maps=[]
    a,b=[{r['name']:r for r in rows} for rows in (left,right)]
    require(len(left)==len(right)==100 and set(a)==set(b) and len(a)==100,'dev panel')
    for key in a:
        x=a[key];y=b[key];s=x['commands'];t=y['commands']
        diff=next((i+1 for i,(u,v) in enumerate(zip(s,t)) if u!=v),min(len(s),len(t))+1 if s!=t else None)
        maps.append(dict(id=key,skill=labels.get(key,'other'),left=x['success'],right=y['success'],first=diff,
           statuses=[x['status'],y['status']],steps=[len(s),len(t)],services=[x['services'],y['services']],
           returns=[x['actual_return'],y['actual_return']]))
    total=lambda side:dict(Counter(r['skill'] for r in maps if r[side]))
    return dict(identical=sum(r['first']==None for r in maps),common=sum(r['left'] and r['right'] for r in maps),
       gained=[r['id'] for r in maps if r['right'] and not r['left']],lost=[r['id'] for r in maps if r['left'] and not r['right']],
       left=total('left'),right=total('right'),maps=maps)
def logits_starts(network):
    ids=course.assess_rows('dev')
    network.eval()
    with torch.inference_mode():
        x=[observation(course.CourseRide(r).view()) for r in ids]
        q=torch.cat([network(*batch(x[j:j+32],'cuda')) for j in range(0,len(ids),32)])
        top=q.topk(2).values
    return dict(ids=[r['name'] for r in ids],q=q.tolist(),action=q.argmax(1).tolist(),margins=(top[:,0]-top[:,1]).tolist())
