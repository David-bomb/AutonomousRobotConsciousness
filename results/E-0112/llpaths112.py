"""M-33. Read only the saved trajectories in the LLDS interventions, compare failures and visible cues."""
from scope112 import *
import cutlist112
import servicepath112 as service,llimpact112 as compare,llbudget112 as controls
import collections
t=compare.tx;dev=service.dev;loops=service.beh.loop
ENTRY=Path(__file__);BASE=X/'checks/llds-transfer-paths'/digest(ENTRY)[:10]
def stages(case):
    if case=='equal':
        report=read(controls.BASE/'verified.json')
        require(report['plan']==digest(controls.EARLY),'equal schedule')
        tags={k:(controls.BASE/k,'common-384')for k in controls.CASES}
        return {'384':tags},report['effects'],controls.CONTRAST
    online=case in ('R28','R34');k={'W1':'W1','A11':'A11','R28':'W1','R34':'A11'}[case]
    file=compare.BASE/(('fixed'if case=='A11'else case)+'.json')
    result=read(file)
    home='online'if online else 'offline'
    roots={'old':compare.f.prior(home,k),'new':compare.f.BASE/home/k}
    order=[('old','new')]
    if case=='A11':roots['fixed']=compare.f.BASE/'fixed/A11';order+=[('old','fixed'),('fixed','new')]
    cfg=read(roots['new']/'registration.json')['spec']
    points=[65536]if online else cfg['sites']
    labels={str(b):{v:(path,(cfg['name']if online else k)+'-'+str(b))for v,path in roots.items()}for b in points}
    return labels,result['effects'],order
def one(arena,work,token):
    require(digest(work/'registration.json')==read(work/'verified.json')['registration'],'signature')
    measured=dev.one(work.relative_to(X).as_posix(),token,arena)
    records={r['name']:r for r in read(work/'A'/token/'dev.json')}
    classified={};result=collections.Counter()
    for k,r in records.items():
        v,i=service.inspect(r,arena[k]);classified[k]=dict(**v,**i)
        result[v['category']]+=1
    return records,dict(path=name(work),tag=token,bound=digest(work/'verified.json'),scores=measured,classes=result,detail=classified)
def change(x,y,obs,step):
    c1=x['commands'];c2=y['commands']
    require(c1[:step-1]==c2[:step-1]and c1[step-1]!=c2[step-1],'different command')
    sim=loops.course.CourseRide(obs)
    for code in c1[:step-1]:require(not sim.step(int(code))[1],'premature end')
    v=sim.view()
    return dict(first=step,position=list(v.position),window=list(v.window),goal=[v.dx,v.dy],fuel_distance=v.fuel_distance,
         repair_distance=v.repair_distance,previous=v.last_move.name if v.last_move is not None else None,
         moved=v.moved,actions=[int(c1[step-1]),int(c2[step-1])])
def review(case):
    labels,reports,order=stages(case);arena=dev.panel();observed={v['name']:v for v in loops.course.assess_rows('dev')}
    require(set(arena)==set(observed)and len(arena)==100,'dev only')
    dst=BASE/case
    src=controls.BASE/'verified.json'if case=='equal'else compare.BASE/(('fixed'if case=='A11'else case)+'.json')
    cfg=save(dst/'registration.json',dict(source=digest(src),evidence={name(p):digest(p) for p in (ENTRY,Path(dev.__file__),
        Path(loops.__file__),Path(service.__file__),Path(cutlist112.__file__),compare.ENTRY,controls.ENTRY,dev.OUT/'panel.json')},
        endpoint=case,method='Stored greedy decisions, no new model evaluation or selection. View before the first changed command.'))
    results={}
    for step,arms in labels.items():
        values={k:one(arena,*v)for k,v in arms.items()};transitions={}
        for x,y in order:
            rel=x+'--'+y if case=='equal'else x+'-'+y
            recorded=reports[rel]['comparison']if case=='equal'else reports[step]['comparison']if case.startswith('R')else reports[rel]['sites'][step]['comparison']
            a,b=values[x][0],values[y][0];joined=t.compare(list(a.values()),list(b.values()))
            require(joined==recorded,'paired score')
            cards={};matrix=collections.Counter();signals=collections.Counter()
            for item in joined['maps']:
                k=item['id'];v,u=(values[j][1]['detail'][k] for j in (x,y))
                matrix[v['category']+'->'+u['category']]+=1
                if item['left']==item['right']:continue
                cue=change(a[k],b[k],observed[k],item['first'])
                evt='gained'if item['right']else'lost'
                fail=u if evt=='lost'else v
                signals['/'.join((evt,fail['skill'],fail['result'],fail['category']))]+=1
                traces=[loops.trace(r[k],observed[k])for r in (a,b)]
                cards[k]=dict(change=evt,inputs=cue,record=item,trace=traces,before=v,after=u)
            require(len(cards)==len(joined['gained'])+len(joined['lost']),'changes')
            transitions[rel]=dict(matrix=matrix,signals=signals,changed=cards)
            print(case,step,rel,dict(signals),flush=True)
        results[step]=save(dst/(step+'.json'),dict(scores={k:r[1]for k,r in values.items()},differences=transitions))
    print(name(dst),save(dst/'verified.json',dict(registration=cfg,results=results)))
if __name__=='__main__':
    t.torch.set_num_threads(1)
    for mode in sys.argv[1:]:review(mode)
