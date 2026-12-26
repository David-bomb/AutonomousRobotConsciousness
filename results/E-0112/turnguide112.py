"""H-33: separate 180-degree proposal on approved original train maps; one first decision per task."""
from scope112 import *
import cutlist112
import turnarchive112 as cap,side112 as side,guide112 as first
import collections,copy,numpy as np,io
from unittest.mock import patch
ENTRY=Path(__file__);ROOT=X/'native-rotation';SEED=95002
NAMES=('packed_grid','geometry','local','winner','prior','weight','loser')
DTYPE=('u1','i2','f4','i4','f4','f4','i4')
SOURCE=[ENTRY,cap.ENTRY,Path(cutlist112.__file__),*first.GCODE,*side.raw_inputs(),side.shelf()/'verified.json']
def plan():
    cap.verify(False)
    previous=read(cap.REGISTER)
    actor=side.binding('A')
    require(actor['actor']==previous['parent'] and actor==side.binding('B'),'common input')
    original=read(side.SIDESET/'registration.json')['spec']
    require(original['teacher']==actor and digest(side.shelf()/'eligibility.json')==original['cert'],'same population')
    require(not (X/'students/S38').exists(),'pre-student registration')
    spec=dict(seed=SEED,teacher=actor,cert=original['cert'],criterion=original['criterion'],before=digest(cap.REGISTER),
        mode='New H-33 control after two signed refusals. Fixed nomination, one training pair per task. No selection by dev.',
        unchanged='340 canonical corridors only. Recompute each task from approved training inputs, no rejected cases as training inputs.',
        additional='380 native maps. Greedy original S37 and same policy with 180 degree presentation. Project moves back. No preselection by success.',
        compare='Keep earlier native-route proposal if decisive. Else use native half-turn first disagreement only if it flips success. Resume greedy S37 for either. Both signs.',
        report='Census for all three variants. Require paired proof of original attempts and physical travel before S38. No fallback on rejection.')
    print(name(ROOT),side.paired_register(ROOT,spec,SOURCE),flush=True)
def as_native(row,e,net,shape):
    other=e.transformed(row,2,False)
    require(row['name'].find('train')>=0 and other['grid']==[s[::-1]for s in reversed(row['grid'])]and
        shape(other['grid'])==shape(row['grid'])==row['geometry'],'same certified native shape')
    orig=e.rides(net,[other],0.,SEED)[0]
    moves=e.action_map(2,False)
    require(moves==[2,3,0,1,6,7,4,5],'involution')
    b=side.course.CourseRide(row);p=side.course.CourseRide(other)
    w,h=len(row['grid'][0]),len(row['grid'])
    def aligned():
        u,v=b.view(),p.view()
        require(u.position==(w-1-v.position[0],h-1-v.position[1]) and (u.dx,u.dy)==(-v.dx,-v.dy)and
             tuple(s[::-1]for s in reversed(v.window))==tuple(u.window)and
             tuple(s[::-1]for s in reversed(v.memory))==tuple(u.memory)and
             (u.fuel_distance,u.repair_distance)==(v.fuel_distance,v.repair_distance),'observations must rotate')
    for j,key in enumerate(orig['commands'],1):
        aligned()
        require(b.step(moves[int(key)])[1]==p.step(int(key))[1]==(j==orig['steps']),'projection terminal')
    out=b.record()
    require(p.record()==orig and out['commands']==''.join(str(moves[int(c)])for c in orig['commands'])and
        all(out[k]==orig[k]for k in ('success','status','steps','actual_return','penalty','services','bumps','stale','repairs','refuels','coverage','shortest')),'native projection')
    return orig,out
def fork(row,ctx,prior,baseline,projected):
    key=row['task_id'];e=ctx['e'];actor=ctx['actor']
    x=baseline['commands'];y=projected['commands'];sim=side.course.CourseRide(row)
    i=next((j for j,(u,v)in enumerate(zip(x,y))if u!=v),None)
    r=dict(task=key,family=row['family'],method='rotation-first-only',withheld_geometry=prior['narrow_geometry'],step=i,
       original=baseline,proposal=sha(pack(projected)),label=False)
    if i is None:
        require(projected==baseline,'unmatched prefix');return r,None
    for cmd in x[:i]:require(not sim.step(int(cmd))[1],'overrun')
    cache={}
    require(e.drive(actor,copy.deepcopy(sim),cache)[1]==baseline,'registered policy')
    alt=sim.record()if sim.step(int(y[i]))[1]else e.drive(actor,sim,cache)[1]
    require(alt['commands'][:i+1]==y[:i+1]!=x[:i+1],'one switch')
    r.update(counterfactual=alt)
    if alt['success']==baseline['success']:return r,None
    good=bool(alt['success']);pos,neg=(alt,baseline)if good else (baseline,alt)
    win=int(pos['commands'][i]);lose=int(neg['commands'][i])
    tag=dict(step=i,cmd=win,reward=pos['actual_return'])
    items=[]
    for j,s in enumerate(e.orientations(row,tag,pos,actor)):
        perm=e.action_map(j%4,j>=4)
        u=side.course.CourseRide(e.transformed(row,j%4,j>=4))
        for t,k in enumerate(neg['commands'],1):require(u.step(perm[int(k)])[1]==(t==neg['steps']),'negative end')
        v=u.record()
        require(all(v[k]==neg[k]for k in ('success','steps','actual_return','penalty','shortest','refuels','repairs','status','bumps'))and
            s[3]==perm[win]!=perm[lose],'rotated pair')
        items.append((*s,perm[lose]))
    require(len(items)==8,'views')
    r.update(label=True,winner=win,loser=lose,helpful=good)
    return r,{k:np.asarray(items,dtype=d)for k,items,d in zip(NAMES,zip(*items,strict=True),DTYPE,strict=True)}
def output(home,k,v,a):
    path=home/'tasks'/(k+'.json')
    if a is not None:v=dict(v,file=side.save_np(path.with_suffix('.npz'),a))
    return v,save(path,v)
def verdict(cases,pilot):
    yes=[v for v in cases if v['helpful']];n=len(yes)
    ext=sum(q['task']not in pilot for q in yes)
    families=sorted({q['family']for q in yes})
    cnt=dict(helpful=n,protective=len(cases)-n,outside=ext,families=families)
    return dict(**cnt,gate=bool(n>=45 and len(cases)-n>=8 and ext>=15 and len(families)>=6))
def work(arm):
    require(arm in ('A','B'),'worker')
    with patch.object(side,'SIDESET',ROOT):
        root,home,reg,spec,ctx,pilot,opened=side.prepare_side(arm)
    require(spec['seed']==SEED and len(pilot)==240 and len(ctx['pool'])==720 and len(ctx['rows'])==960,'population')
    ctx['root']=home/'corridor'
    pools={k:[] for k in ('corridor','direct','rotation','combined')}
    arrays=collections.defaultdict(list);cases={};detail={};missing=[];extra=collections.Counter()
    def entry(k,d):return dict(task=k,family=d['family'],helpful=d['helpful'],step=d['step'])
    with side.torch.no_grad():
        for i,k in enumerate(sorted(ctx['pool']),1):
            require(ctx['process'](k)==k,'corridor receipt')
            path=ctx['root']/'tasks'/(k+'.json')
            v=read(path);orig=digest(path);a=None
            info=dict(reference=orig)
            if not v.get('withheld'):
                if 'file'in v:
                    require(digest(path.with_suffix('.npz'))==v['file'],'original')
                    with np.load(path.with_suffix('.npz'),allow_pickle=False)as data:a={n:data[n]for n in NAMES}
                    for key in ('corridor','direct','rotation'):pools[key].append(entry(k,v))
                tag='corridor'
            else:
                missing.append(k)
                row=ctx['rows'][k]
                w,x=first.one(k,ctx,v)
                original,pr=as_native(row,ctx['e'],ctx['actor'],ctx['shape'])
                u,y=fork(row,ctx,v,w['original'],pr)
                w,native=output(home/'direct',k,w,x)
                u,rot=output(home/'rotation',k,u,y)
                info.update(direct=native,rotation=rot,rides=save(home/'proposals'/(k+'.json'),dict(rotated=original,native=pr)))
                if x is not None:pools['direct'].append(entry(k,w))
                if y is not None:pools['rotation'].append(entry(k,u))
                if x is not None or y is None:tag='direct';v,a=w,x
                else:tag='rotation';v,a=u,y
                extra.update(trials=1,direct=x is not None,rotation=y is not None,both=x is not None and y is not None,added=tag=='rotation')
            if a is not None:
                pools['combined'].append(entry(k,v))
                for n in NAMES:arrays[n].append(a[n])
            v,h=output(home,k,v,a)
            require(h==info['reference'if tag=='corridor'else tag],'same selected label')
            cases[k]=h;detail[k]=dict(info,chosen=tag)
            if i%80==0:print(utc(),arm,i,len(missing),len(pools['combined']),flush=True)
    require(len(missing)==380 and len(cases)==720,'same certificate universe')
    scores={k:verdict(m,pilot)for k,m in pools.items()}
    active=scores['combined']
    parents=pools['combined'];stats={s:active[s]for s in ('helpful','protective')}
    file=side.save_np(home/'native-states.npz',{n:np.concatenate(arrays[n])for n in NAMES})
    mx=save(home/'comparison.json',dict(steps=detail,proposals=pools,counts=scores,overlap=extra))
    h=save(home/'result.json',dict(registration=reg,parents=parents,cases=cases,stats=stats,extension=active['outside'],
        families=len(active['families']),withheld=missing,file=file,comparison=mx,eligible_fixed_pilot=False,eligible_alternative=active['gate']))
    proof=dict(registration=reg,result=h,stats=stats,gate=active['gate'],extension=active['outside'],families=len(active['families']),
               diagnostic=True,comparison=mx,withheld=len(missing),file=file)
    save(home/'read-set.json',sorted(opened));side.wait_peer(root,arm,'complete',proof)
    save(home/'done.json',proof);print(arm,proof,flush=True)
    require(active['gate'],'unqualified rotation study')
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='run':plan();side.run_pair(ENTRY,ROOT,[])
    else:work(mode)
