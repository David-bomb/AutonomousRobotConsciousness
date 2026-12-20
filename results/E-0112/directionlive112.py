"""M-08. Compare direct precedence with the shortest bidirectional candidate, on certified teaching shapes only."""
from scope112 import *
import cutlist112
import intakegate112 as extra, corridor112 as corr, side112 as side, sideorigin112 as attribution
import walkproof112 as motion
ENTRY=Path(__file__);BASE=X/'checks/direction-live'/digest(ENTRY)[:10]
def physical(g,r):
    d=g.distance()
    motion.audit(g,r,(d,g.least(d)))
    return {f:r[f]for f in ('status','steps','actual_return','bumps','refuels','repairs')}
def decisions(t,label,ctx,route,approved):
    root=BASE/'tasks'/label
    ctx.update(root=root,pool={t:dict(record=route)},which='A')
    ctx['process'](t)
    fn=root/'tasks'/(t+'.json')
    d=read(fn)
    require(('narrow' in d)==approved,'authorization before action')
    if 'file'in d:require(digest(fn.with_suffix('.npz'))==d['file'],'tensor')
    return d,digest(fn)
def scan():
    aux=extra.verified('returning')
    src=extra.BASE/'returning/verified.json'
    license=read(side.shelf()/'eligibility.json')
    proof=corr.OUT/'live/verified.json'
    control=read(proof)
    root,arms,rows,pool,done,selected=corr.inputs('live')
    require(control['result']==done['result']and control['registration']==done['registration'] and
        control['control']==digest(side.shelf()/'eligibility.json'),'side receipt')
    cases=aux['differences']
    approved=set(license['shapes'])
    paths=[ENTRY,src,Path(cutlist112.__file__),Path(side.__file__),Path(extra.__file__),Path(corr.__file__),Path(motion.__file__),
        side.shelf()/'eligibility.json',proof,root/'registration.json',root/'A/result.json',
        side.INVENTORY/'verified.json',Path(corr.service.__file__),X/'lengths112.py',Path(attribution.__file__),
        F/'reverse_native_expansion.py',F/'reverse_unreached_exploration.py',side.E9_ROOT/'side109.py']
    prereq=dict(inputs={name(q):digest(q)for q in paths},cases=sorted(cases),approved_population=aux['allow'],
        criterion='Use earliest shortest (length, commands) candidate per original rule or across directions. Compare eligibility, S37 trajectory and first switch. No feedback. Count actual exposures only.')
    reg=save(BASE/'registration.json',prereq)
    candidate={k for k in cases if k in pool}
    require(candidate==(set(cases) if aux['allow']else set()),'admission')
    if candidate:
        side.cpu_only()
        m,st=side.source_receipt(side.own_graduate('S37'),'A')[:2]
        sec,b=side.own_teacher('second','A')
        teacher=read(root/'registration.json')['spec']['teacher']
        require(teacher['actor']==side.receipt(m) and b['result']==teacher['second'],'policy')
        ctx=side.functions()
        def checked(p,h):
            require(p.parent==sec/'tasks' and digest(p)==h,'native teacher evidence')
            return p
        ctx.update(e=side.pair_env(),rows=rows,labels=read(sec/'result.json')['files'],actor=side.mknet(st['net']),K=sec.parent.parent,
           SEED=95002,cert=approved,filesame=checked,bind=save,obj=save,np=side.np,io=side.io,check=require,read=read,deepcopy=side.copy.deepcopy)
        side.history112.extract(side.E9_ROOT/'side109.py',['process'],ctx)
    findings={}
    for task,pair in cases.items():
        a=motion.Arena(rows[task])
        one,two=pair['selected'],pair['other']
        require((two['steps'],two['commands'])<(one['steps'],one['commands']),'different optimum')
        if task in candidate:
            require(pool[task]['record']==one and pool[task]['source']=='add46','precedence')
        outcomes={}
        for key,v in pair.items():
            shape=corr.service.shape(corr.narrow(a,v))
            w=dict(record=physical(a,v),commands=sha(v['commands'].encode()),geometry=shape,certified=shape in approved,admitted=task in candidate)
            if task in candidate:
                x,h=decisions(task,key,ctx,v,shape in approved)
                require(shape==x['narrow_geometry'],'canonical shape')
                if key=='selected':
                    require(h==selected['cases'][task] and ('file'in x)==any(q['task']==task for q in selected['parents']),'selected decision')
                w.update(decision=h,issued_label='file' in x)
                if shape in approved:
                    narrow=motion.Arena(dict(rows[task],grid=corr.narrow(a,v),name=rows[task]['name']+'-side-tight',geometry=shape))
                    w.update(rollout=physical(narrow,x['narrow']),actions=x['narrow']['commands'],
                        first=x['step'],winner=x.get('winner'),loser=x.get('loser'),helpful=x.get('helpful'))
                    if x['counterfactual']:w['switched']=physical(a,x['counterfactual'])
            outcomes[key]=w
        findings[task]=outcomes
    baseline={k for k,v in pool.items()if v['source']=='add46'}
    require(len(baseline)==aux['added'],'admitted total')
    print(name(BASE),save(BASE/'verified.json',dict(registration=reg,differences=findings,admitted=sorted(baseline),
        reference=done['result'],count=len(cases),passed=aux['allow'])),len(cases),len(baseline),flush=True)
def join():
    main=read(BASE/'verified.json')
    require(main['registration']==digest(BASE/'registration.json'),'registration')
    for s,h in read(BASE/'registration.json')['inputs'].items():require(digest(D/s)==h,'upstream')
    folder=attribution.BASE/'live'
    check=read(folder/'verified.json');p=folder/'issued.json'
    require(check['code']==digest(Path(attribution.__file__)) and check['by_task']==digest(p),'issue evidence')
    winners=read(p)
    require(sum(v['hits'] for v in winners.values())==49152,'exposures')
    issued={t:winners[t]for t in main['admitted'] if t in winners}
    detail={}
    for t,pair in main['differences'].items():
        w=issued.get(t)
        if w and 'direct'not in w['labels']:require(pair['selected']['issued_label'],'wrong choice')
        detail[t]=dict(decision=w,exposures=w['hits']if w else 0)
    print(name(BASE),save(BASE/'issued-proof.json',dict(control=digest(BASE/'verified.json'),ledger=digest(folder/'verified.json'),
        selected=issued,changed=detail,exposures=sum(w['hits'] for w in issued.values()),
        effect='Author of a consumed label is distinguishable from influence on parameters. Alternative labels were not trained.')),
        len(issued),sum(w['hits']for w in issued.values()))
if __name__=='__main__':{'scan':scan,'join':join}[sys.argv[1]]()
