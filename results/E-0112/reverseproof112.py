"""M-36. Check backward physics separately. Unreachable is a category, not a detour."""
from scope112 import *
import cutlist112
import walkproof112 as motion
from walkproof112 import grade
from collections import Counter,defaultdict,deque
import math
ENTRY=Path(__file__);BASE=X/'checks/reverse-feasibility'/digest(ENTRY)[:10]
OLD=X/'checks/returning/3863a1a088'
MOTION='6a7c754bfe0bea28b08059a5791596cc7ec98e78e546f3f48e124aef455c762b'
# Based on the archived independent audit, modified only for infeasible resource bounds.
def backaudit(g,r,lengths):
    direct,real=lengths
    row=g.row
    pos=g.a;fuel=g.fuel;health=g.health;area=g.mask(pos)
    last=0;bumps=0;refuels=repairs=0;sites='';arm=None
    course=row['name'];stem,flag,rad=course.rpartition('-short')
    moved=bool(flag and rad.isdecimal()and row.get('parent')==stem)
    cross=row.get('junction')if not moved else None
    junc=(cross[1]+1)*g.p+cross[0]+1 if cross else None
    commands=r['commands'];status='RUNNING'
    for n,key in enumerate(commands,1):
        a=ord(key)-48
        if status!='RUNNING'or not 0<=a<8:raise ValueError(('out of time',n))
        dest=g.moves(pos)[a]
        health-=1-n%2;fuel-=1
        if pos==dest:bumps+=1
        else:
            if pos==junc and arm is None:
                dx=dest%g.p-pos%g.p;dy=dest//g.p-pos//g.p
                ax,ay=row['arm_delta']
                if ax*dx+ay*dy:arm=(dx,dy)==(ax,ay)
            pos=dest
            cell=g.map[pos]
            if cell=='F':
                fuel=100;refuels+=1
                if 'F'not in sites:sites+='F'
            elif cell=='R':
                health=100;repairs+=1
                if 'R'not in sites:sites+='R'
            added=g.mask(pos)
            if added&~area:area|=added;last=n
        if pos==g.b:status='SUCCESS'
        elif not fuel:status='EMPTY'
        elif not health:status='BROKEN'
        elif n==g.limit:status='LIMIT'
    steps=len(commands);won=int(status=='SUCCESS')
    require(steps and status!='RUNNING','premature end')
    stage=row.get('stage')if not moved else None
    qualified=bool(won)
    if not moved:
        if row.get('tier')==1:qualified=bool(won and steps==1)
        elif stage==1:qualified=bool(won and steps<=direct+1)
        elif stage==2 and cross:qualified=bool(won and arm)
        elif stage in (4,5):
            need=row['required']
            actual=sites if row['group']>=2 else ''.join(c for c in sites if c in need)
            qualified=bool(won and actual==need)
    require(direct is not None and (real is not None or not won),"unreachable goal reached")
    cost=grade(steps,real)if won else 0.
    model=dict(name=course,family=row['family'],status=status,w=g.w,h=g.h,steps=steps,success=won,bonus=won,
               bumps=bumps,refuels=refuels,repairs=repairs,stale=steps-last,reward='log-linear-exp',services=sites,
               first_arm=arm,qualified=qualified,stage=stage,shortest=real,group=row.get('group')if not moved else None,
               geometry=row.get('geometry')if not moved else None)
    if moved:model['exercise']='short_navigation'
    if 'bypass_direction'in row and not moved:model['bypass_direction']=row['bypass_direction']
    floating=dict(actual_return=won-cost,penalty=cost,coverage=area.bit_count()/g.n,length=steps/(g.w+g.h))
    bad={k:(r.get(k,'absent'),v)for k,v in model.items()if k not in r or r[k]!=v}
    for k,v in floating.items():
        if k not in r or not math.isclose(r[k],v,rel_tol=0,abs_tol=1e-14):bad[k]=(r.get(k),v)
    if bad:raise ValueError(('physical delta',course,commands[:60],bad))
    return dict(rides=1,steps=steps,bumps=bumps,refuels=refuels,repairs=repairs,success=won,qualified=qualified,short=moved,
              paid=bool(cost),unreachable=real is None,detour=real is not None and real>direct,optimal_detour=bool(won and real is not None and real>direct and not cost),**{status:1})
def make(row):
    arena=motion.Arena(dict(row,name=row['name']+'-reversed',parent=row['name'],
        grid=[s.translate(str.maketrans('AB','BA'))for s in row['grid']]))
    shortest=arena.distance();physical=arena.least(shortest)
    require(shortest==row['shortest'] and shortest is not None,'symmetric grid')
    todo=deque([arena.a]);distance={arena.a:0}
    while todo:
        i=todo.popleft()
        for j in arena.moves(i):
            if j not in distance:distance[j]=distance[i]+1;todo.append(j)
    require(distance[arena.b]==shortest,'geometry distance')
    return arena,(shortest,physical),distance
def inverse(g,source,back,w):
    cur=g.a;far=0;undo=[];last_origin=0
    for key in back['commands']:
        j=g.moves(cur)[int(key)]
        if cur!=j:
            require(g.moves(j).count(cur)==1,'unique reverse move')
            undo.append(str(g.moves(j).index(cur)))
            if j==g.a:last_origin=len(undo)
        cur=j
        far=max(far,source[cur])
    require(far==w['outward']and back['success']==(cur==g.b),'outward')
    event=w['native']
    if not back['success']:
        require(event is None,'reverse failure emitted a native path')
        return
    require(event is not None,'missing replay')
    reverse=''.join(reversed(undo))
    first_hit=len(undo)-last_origin
    require(reverse.startswith(event['commands']) and event['bumps']==0 and len(event['commands'])<=first_hit and
        (len(event['commands'])==first_hit)==bool(event['success']),'inverse order')
    return first_hit,len(undo)
def check(row,pair,orig,totals,capture):
    home=motion.Arena(row)
    other,path,dist=make(row)
    require(orig==[path[0],row['feasible_length']] and orig[1] is not None,'forward minimum')
    require(pair['reverse_feasible']==(path[1]is not None),'backward status')
    require(all(len(pair[k])==33 for k in ('forward','back','inverse')),'attempts')
    report=Counter(maps=1)
    for r in pair['forward']:
        v=motion.audit(home,r,orig);report.update(forward=1,won_forward=v['success'])
    for b,w in zip(pair['back'],pair['inverse'],strict=True):
        v=backaudit(other,b,path)
        if path[1]is not None:
            compare=motion.audit(other,b,path)
            require(all(v[k]==n for k,n in compare.items()),'feasible regression')
        elif not capture:
            try:motion.audit(other,b,path)
            except TypeError as exc:
                require('NoneType'in str(exc)and '>'in str(exc),'wrong error')
                capture.update(error=str(exc),name=b['name'],hash=sha(pack(b)),forward=orig,backward=path)
            else:raise ValueError('missing failure')
        report.update(reverse=1,won_reverse=v['success'],reverse_steps=v['steps'],back_failure=int(not b['success']),
             impossible=int(path[1]is None),reverse_failed_despite_solution=int(path[1]is not None and not b['success']))
        edge=inverse(other,dist,b,w)
        if w['native']is not None:
            z=motion.audit(home,w['native'],orig)
            report.update(restored=1,restored_wins=z['success'],failed_conversion=1-z['success'],
                early_goal=int(eventual:=bool(z['success'] and edge[0]<edge[1])),unused_after_goal=(edge[1]-edge[0])if eventual else 0)
        if w['outward']>=24:report['outward_attempts']+=1
    require(report['reverse']==report['impossible']+report['reverse_failed_despite_solution']+report['won_reverse']
             and report['restored']==report['won_reverse']==report['restored_wins']+report['failed_conversion'],'decomposition')
    report.update(far=int(report['outward_attempts']>0),direct=int(report['won_forward']>0),inverse=int(report['restored_wins']>0),
                  new=int(report['won_forward']==0 and report['restored_wins']>0))
    totals.update(report)
    return dict(forward=orig,backward=path,counts=report)
def refusal(fn,*args):
    try:fn(*args)
    except ValueError as ex:return str(ex)[:130]
    raise ValueError('accepted invalid record')
def run(mode):
    require(digest(Path(motion.__file__))==MOTION,'independent comparison version')
    if mode=='historical':
        p=OLD/'hist/result.json';require(digest(p)==read(OLD/'verified.json')['data'],'archived manifest')
        data=read(p);root=OLD;arms=['hist'];proof=OLD/'verified.json'
    else:
        import intakegate112 as extra
        require(mode=='live','mode')
        root=X/'returning';arms='AB';extra.verified('returning')
        data=extra.paired_payload(root)[0];proof=extra.BASE/'returning/verified.json'
    base=BASE/mode
    paths=[ENTRY,Path(motion.__file__),X/'lengths112.py',X/'layout/verified.json',Path(cutlist112.__file__),proof,root/'registration.json',
        root/arms[0]/'pilot.json',F/'reverse_unreached_exploration.py',F/'reverse_native_expansion.py',F/'reverse_own_traces.py']
    if mode=='live':paths+=[BASE/'historical/verified.json',X/'intakegate112.py']
    reg=save(base/'registration.json',dict(inputs={name(q):digest(q)for q in paths},
             rule='Separate reachability, actual resource-limited performance, projection into native moves and pilot decisions. No rollouts.'))
    require(data['gate']==digest(root/arms[0]/'pilot.json'),'pilot proof')
    first=read(root/arms[0]/'pilot.json');pilot=set(first['ids'])
    _,known=motion.materials();rows={r['task_id']:r for r in motion.curriculum()['family']['native']}
    details={};origin={};totals=defaultdict(Counter);mutations={}
    for i,(t,h)in enumerate(sorted(data['files'].items()),1):
        for arm in arms:
            q=root/arm/'tasks'/(t+'.json');require(digest(q)==h,'accepted case')
        case=read(q);possible=case['reverse_feasible'];role='possible'if possible else 'impossible'
        z=check(rows[t],case,known[t],totals[role],origin);details[t]=z
        if t in pilot:totals['pilot_'+role].update(z['counts'])
        if role not in mutations:
            arena,lengths,d=make(rows[t]);r=case['back'][0];w=case['inverse'][0]
            tests=[refusal(backaudit,arena,dict(r,success=int(not r['success'])),lengths),
                   refusal(backaudit,arena,dict(r,actual_return=float(r['actual_return'])+.01),lengths),
                   refusal(backaudit,arena,dict(r,shortest=0),lengths),
                   refusal(inverse,arena,d,r,dict(w,outward=w['outward']+1))]
            if not possible:tests.append(refusal(backaudit,arena,dict(r,shortest=lengths[0]),lengths))
            mutations[role]=tests
        if 'restored'not in mutations and z['counts']['won_reverse']:
            arena,lengths,d=make(rows[t]);r,w=next((x,y)for x,y in zip(case['back'],case['inverse'])if x['success'])
            mutations['restored']=[refusal(inverse,arena,d,r,dict(w,native=None)),
                refusal(inverse,arena,d,r,dict(w,native=dict(w['native'],bumps=1)))]
        if i%50==0:print(mode,i,flush=True)
    family=lambda ids:sorted({rows[t]['family'] for t in ids})
    solved={t for t,z in details.items()if z['counts']['direct']or z['counts']['inverse']}
    new={t for t,z in details.items()if z['counts']['new']}
    valid={t for t,z in details.items()if z['backward'][1]is not None}
    far={t for t,z in details.items()if z['counts']['far']}
    def probe(ids):
        a,b=ids&solved,ids&far
        return dict(wins=len(a),far=len(b),families=family(b),expand=len(a)>=3 or (len(b)>=10 and len(family(b))>=3))
    trial=probe(pilot);subset=probe(pilot&valid)
    require(pilot<=set(details) and first['gate']==trial['expand']and sorted(pilot&far)==first['outward'] and sorted(pilot&solved)==first['wins'],'pilot')
    require(solved==set(data['best']),'proven trajectories')
    eligible=len(new)>=20 and len(family(new))>=4
    if mode=='historical':require(len(details)-len(valid)==53 and eligible and trial['expand']and origin,'historic proof')
    else:
        info=extra.verified('returning')
        require(info['eligible']==eligible and info['allow']==(eligible and trial['expand']) and len(new)==info['use'],'selection')
    issue=dict(code=digest(ENTRY),registration=reg,proof=save(base/'cases.json',details),totals=totals,negative=mutations,first=origin,
        n=len(details),possible=len(valid),pilot=trial,pilot_impossible=len(pilot-valid),pilot_excluding_impossible=subset,
        direct_impossible=len(solved-valid),new=len(new),families=family(new),eligible=eligible,accepted=trial['expand']and eligible)
    print(name(base),save(base/'verified.json',issue),issue['n'],issue['possible'],len(new),len(solved),trial,subset)
if __name__=='__main__':run(sys.argv[1])
