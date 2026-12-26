"""H-24. Inspect paired cases, compare teacher switches and re-derive both training gates.
No inference, no teacher selection on dev. Passes are certificates of evidence, not success scores.
"""
from scope112 import *
import collections,random,zlib,ast
import walkproof112 as physics,engine112 as runtime,policy_impl
import numpy as np
HERE=Path(__file__);BASE=X/'checks/teacher-gates'/digest(HERE)[:10]
FILES=['paired_policy_suffix','paired_policy_data','second_policy_decisions','second_policy_student']
def course(stage):return 'first' if stage in ('H29','S37','chosen','prior','H33','chosen-online','prior-online')else 'second' if stage=='S38' else None
def rules():
    return {f:digest(F/(f+'.py'))for f in FILES}
def gate(stage,info):
    if stage=='first':
        return dict(entry=min(info['gained'],info['lost'])>=20,
                training=info['rescued_views']>=40 and info['rescued_tasks']>=20 and info['rescued_families']>=4)
    require(stage=='second','case')
    return dict(training=info['alternate']>=60 and info['alternate_parents']>=30 and info['alternate_families']>=4)
def test():
    out={};tests={}
    for what,need in [('first',dict(gained=20,lost=20,rescued_views=40,rescued_tasks=20,rescued_families=4)),
                      ('second',dict(alternate=60,alternate_parents=30,alternate_families=4))]:
        for key in need:
            for delta in (-1,0,1):
                data=dict(need);data[key]+=delta
                ok=all(gate(what,data).values())
                require(ok==(delta>=0),'boundary')
                tests[what+'/'+key+str(delta)]=ok
    for label in FILES:
        code=ast.parse((F/(label+'.py')).read_text('utf-8-sig'))
        out[label]=[ast.unparse(n) for n in ast.walk(code) if (isinstance(n,ast.Assert)and
            any(k in ast.unparse(n.test)for k in ('gained','eligible')))or
            (isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='gate'for t in n.targets))]
        require(out[label],'missing evidence')
    return dict(boundary=tests,predicates=out,sources=rules(),script=digest(HERE))
def alignment(orientation,action):
    q,r=divmod(orientation,4)
    x=action%4
    if q:x=((3 if action>=4 else 0)-x)%4
    return (x+r)%4+(4 if action>=4 else 0)
def validate_np(np_path,annotations,contexts,rotated):
    with np.load(np_path,allow_pickle=False)as data:
        z={k:data[k]for k in data.files}
    require(len(annotations)==len(z['chosen'])==len(z['weight']),'tag count')
    for j,(tag,v)in enumerate(zip(annotations,contexts,strict=True)):
        grid,g,x=policy_impl.encode(v);w,h=grid.shape
        buf=np.zeros((policy_impl.SIDE,policy_impl.SIDE),dtype='uint8');buf[:w,:h]=grid
        require(np.array_equal(z['packed_grid'][j],buf[:,::2]+16*buf[:,1::2])and
            np.array_equal(g,z['geometry'][j]) and np.array_equal(x,z['local'][j]),'teacher observation')
        action=tag['cmd'];critical=tag['kind']=='decision'
        require(z['weight'][j]==np.float32(tag['reward'])and z['critical'][j]==critical and z['old_wins'][j]==(tag['winner']=='old'),'class')
        require(int(np.argmax(z['chosen'][j]))==action and
                np.array_equal(z['hard'][j],np.eye(8,dtype='float32')[action] if critical else z['prior'][j]),'actions')
        if tag['winner']=='new':require(np.array_equal(z['prior'][j],z['chosen'][j]),'teacher')
        elif critical:require(int(z['prior'][j].argmax())!=action,'missing divergence')
    for k in ('chosen','prior','aug_prior'):
        if k not in z:continue
        probs=z[k];require(np.isfinite(probs).all() and np.all(probs>=0) and np.allclose(probs.sum(1),1.,atol=2e-6),'distributions')
    if rotated:
        expected=[a for d in rotated for a in d['labels']]
        require(np.array_equal(z['aug_action'],expected) and len(z['aug_weight'])==len(expected),'orientation action')
        pos=np.flatnonzero(z['critical'])
        require(np.array_equal(z['aug_weight'],np.repeat(z['weight'][pos],8)),'orientation reward')
        for k in ('packed_grid','geometry','local'):require(np.array_equal(z['aug_'+k][::8],z[k][pos]),'identity orientation')
    else:require(not any(k.startswith('aug_')for k in z),'orphan orientation')
def count(row,record,dist,kind,p,counter,stats):
    arena=physics.Arena(row);tid=row['task_id']
    decisions=collections.defaultdict(list);anchors=None;successful_views=set();refs={}
    for actor,other in (('old','new'),('new','old')):
        ref=record['base'][actor]
        require(ref['task']==tid and len(ref.get('sampled',[]))==(8 if kind=='first'else 0),'sampling')
        greedy=ref['greedy'];refs[actor]=greedy
        for ride in (greedy,*ref.get('sampled',[])):stats.update(physics.audit(arena,ride,dist))
        forks=record['case'][actor];points=[d['step']for d in forks]
        require(points==sorted(set(points)) and len(points)<=3,'first median last')
        useful={};tapes=greedy['commands']
        for d in forks:
            t=d['step'];s=d['record'];u=s['commands']
            stats.update(physics.audit(arena,s,dist))
            require(t>=0 and u[:t]==tapes[:t] and u[t]!=tapes[t] and
                    (d['alternative'],d['source_action'])==(int(u[t]),int(tapes[t])),'branch prefix')
            if s['success']!=greedy['success']:useful[t]=d
        env=runtime.course.CourseRide(row);seen={}
        for i,action in enumerate(tapes):
            v=env.view()
            if i in points:require(v not in seen,'late duplicate view')
            seen.setdefault(v,i)
            if i in useful:
                d=useful[i];win=greedy if greedy['success']else d['record']
                if not greedy['success']:successful_views.add(v)
                decisions[v].append((actor if greedy['success']else other,int(win['commands'][i]),win['actual_return'],actor,i,win))
            require(env.step(int(action))[1]==(i+1==len(tapes)),'greedy end')
        if actor=='new':anchors=random.Random('E103-policy-anchor/'+tid).sample(list(seen.items()),min(4,len(seen)))
    bad=0;tags=[];views=[];orient=[];alt=0
    for view,step in anchors:
        views.append(view);tags.append(dict(kind='anchor',winner='new',cmd=int(refs['new']['commands'][step]),reward=1.,source='new',step=step))
    for v,items in decisions.items():
        if len(set(q[:2]for q in items))>1:bad+=1;continue
        winner,cmd,reward,source,i,tape=max(items,key=lambda q:q[2])
        alt+=winner=='old'
        tags.append(dict(kind='decision',winner=winner,cmd=cmd,reward=reward,source=source,step=i))
        views.append(v)
        orient.append(dict(winner=winner,step=i,source=source,commands=tape['commands'],labels=[alignment(j,cmd)for j in range(8)]))
    require(tags==record['tags'] and record['rejected']==bad and orient==record['orient'],'independent labels')
    validate_np(p,tags,views,orient)
    old=refs['old']['success'];new=refs['new']['success']
    counter.update(gained=bool(new and not old),lost=bool(old and not new),common=bool(new and old),
        rescued_views=len(successful_views),rescued_tasks=bool(successful_views),alternate=alt,alternate_parents=alt>0,
        anchors=len(anchors),decisions=len(orient),rejected=bad,oriented=len(orient)*8)
    return bool(successful_views),alt>0
def check(mode,kind):
    runtime.torch.set_num_threads(1)
    historical=mode=='archive';require(mode in ('archive','live') and kind in ('first','second'),'stage')
    target=BASE/mode/kind
    trial=test();save(BASE/'boundaries.json',trial)
    root=X/('historic-teachers'if historical else'teachers')/kind;arms=['hist']if historical else ['A','B']
    proof=read(root/'verified.json')
    require(proof['registration']==digest(root/'registration.json')and not proof['issues'],'receipt')
    for k in arms:
        require(digest(root/k/'result.json')==proof['result'] and
                (historical or read(root/k/'done.json')==proof),'matching parents')
    board=read(root/arms[0]/'result.json');require(board['plan']==proof['registration'] and not board['fail'],'teacher')
    rows=physics.curriculum()['family']['native'];_,lengths=physics.materials()
    require(len(rows)==960 and board['order']==[q['task_id']for q in rows]and set(board['order'])==set(board['files']),'input')
    counter=collections.Counter();stats=collections.Counter();rescued=set();alt=set()
    for i,r in enumerate(rows,1):
        tid=r['task_id'];files=[root/s/'tasks'/(tid+'.json')for s in arms]
        require(all(digest(f)==board['files'][tid]for f in files),'record')
        x=read(files[0])
        require(x['tid']==tid and x['case']['task']==tid and all(digest(f.with_suffix('.npz'))==x['sha']for f in files),'identity')
        a,b=count(r,x,lengths[tid],kind,files[0].with_suffix('.npz'),counter,stats)
        if a:rescued.add(r['family'])
        if b:alt.add(r['family'])
        if i%240==0:print(mode,kind,i,flush=True)
    counter.update(rescued_families=len(rescued),alternate_families=len(alt))
    require(proof['counts']['old']==counter['alternate'] and proof['counts']['new']+proof['counts']['old']==counter['decisions']
        and proof['counts']['anchor']==counter['anchors'] and proof['counts']['rejected']==counter['rejected'],'published count')
    flags=gate(kind,counter);facts={}
    if historical:
        if kind=='first':
            start=F/'achieved34-train/result.json';prior=F/'paired-policy-suffix/result.json'
            source=read(start)['totals'];earlier=read(prior)
            require(all(source[t]==counter[t]for t in ('gained','lost')) and earlier['distinct']==counter['rescued_views']and
                    earlier['useful_parents']==counter['rescued_tasks'] and set(earlier['families'])==rescued and
                    earlier['eligible']==flags['training'],'first historical admission')
            facts[name(start)]=digest(start)
        else:
            prior=F/'second-policy-decisions/data.json';earlier=read(prior)
            require(all(earlier['counts'][k]==counter[k]for k in ('alternate','alternate_parents','anchors','decisions','oriented','rejected'))and
                    set(earlier['families'])==alt and earlier['training_eligible']==flags['training'],'second historical admission')
        facts[name(prior)]=digest(prior);require(all(flags.values()),'historic refusal')
    else:
        pre=BASE/'archive'/kind/'verified.json';require(read(pre)['script']==digest(HERE) and read(pre)['qualified'],'archive proof')
        facts[name(pre)]=digest(pre)
    meta=dict(script=digest(HERE),stage=kind,historical=historical,checked=960,teacher=digest(root/'verified.json'),result=proof['result'],
        sources=rules(),reference=facts,observed=counter,rides=stats,conditions=flags,qualified=all(flags.values()),
        boundary=digest(BASE/'boundaries.json'),limit='Stored trajectories and array checks. Does not infer unobserved action logits or select the winning teacher.')
    save(target/'verified.json',meta)
    print(name(target),dict(counter),flags,flush=True)
if __name__=='__main__':check(*sys.argv[1:])
