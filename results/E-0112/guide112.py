"""H-12 contingency only. No uncertified narrow rollout. Test a single on-map decision on the approved physical train map.
Preserve the complete original attempt and its gate. This is a separate teacher, not a reconstruction of the lost choice."""
from side112 import *
import apprentice112 as student,side112
from unittest.mock import patch
SAFE_SIDE=X/'native-direct'
GCODE=SIDE_CODE+[Path(__file__),Path(student.__file__)]
def refused():
    base=SIDESET
    require((base/'STOP').is_file() and not (base/'verified.json').exists(),'no refusal')
    a,b=[read(base/s/'done.json')for s in ('A','B')]
    require(a==b and a['registration']==digest(base/'registration.json')and not a['gate'] and a['withheld']>0,'geometry refusal')
    for s in 'AB':
        require(read(base/'sync'/s/'complete.json')==a and digest(base/s/'result.json')==a['result'],'frozen preceding result')
    return a
def plan():
    first=refused()
    before=read(SIDESET/'registration.json')['spec']
    require(before['teacher']==binding('A') and first['cert']==before['cert']==digest(shelf()/'eligibility.json'),'frozen choices')
    cfg=dict(teacher=before['teacher'],mode='diagnostic',cert=first['cert'],refused=first,seed=95002,
        criterion=before['criterion'],scope='frozen proof for every authorized corridor, add native first fork only on withheld ones',
        selection='on approved train only, compare first disagreement with own observed winning trajectory. Resume same S37 greedy after one command. Require physical flip. No resampling.')
    return paired_register(SAFE_SIDE,cfg,GCODE+raw_inputs()+[SIDESET/'registration.json',SIDESET/'STOP',shelf()/'verified.json'])
@torch.inference_mode()
def one(key,ctx,first):
    row=ctx['rows'][key];env=ctx['e'];actor=ctx['actor']
    w=verify_physical(row,ctx['pool'][key]['record'])
    require('train' in row['name'] and first.get('withheld') and first['narrow_geometry']not in ctx['cert'],'only on approved native task')
    path=ctx['K']/'second'/ctx['which']/'tasks'/(key+'.json')
    b=read(ctx['filesame'](path,ctx['labels'][key]))['base']['new']['greedy']
    sim=course.CourseRide(row);index=None
    for step,(a,c)in enumerate(zip(b['commands'],w['commands'])):
        if a!=c:index=step;break
        end=sim.step(int(a))[1]
        if end:require(b==w,'confirmed native path');break
    evidence=dict(task=key,method='native-first-only',step=index,original=b,route=sha(pack(w)),family=row['family'],
                   withheld_geometry=first['narrow_geometry'],label=False)
    if index is None:
        require(w['commands']==b['commands'] and w==b,'different terminal')
        return evidence,None
    cache={}
    require(env.drive(actor,copy.deepcopy(sim),cache)[1]==b,'counterfactual baseline')
    move=int(w['commands'][index])
    alt=sim.record()if sim.step(move)[1]else env.drive(actor,sim,cache)[1]
    require(alt['commands'][:index]==b['commands'][:index] and alt['commands'][index]!=b['commands'][index],'fork')
    evidence['counterfactual']=alt
    if b['success']==alt['success']:return evidence,None
    helpful=bool(alt['success']);positive,negative=(alt,b) if helpful else (b,alt)
    winner=int(positive['commands'][index]);loser=int(negative['commands'][index])
    labels=env.orientations(row,dict(step=index,cmd=winner,reward=positive['actual_return']),positive,actor)
    out=[]
    for i,rec in enumerate(labels):
        moves=env.action_map(i%4,i>=4)
        task=env.transformed(row,i%4,i>=4)
        trip=course.CourseRide(task)
        for j,c in enumerate(negative['commands'],1):
            require(trip.step(moves[int(c)])[1]==(j==negative['steps']),'negative terminal')
        require(all(negative[f]==trip.record()[f]for f in ('status','steps','actual_return','bumps','refuels','repairs','success','shortest')),'negative geometry')
        require(rec[3]==moves[winner] and moves[winner]!=moves[loser],'orientation')
        out.append((*rec,moves[loser]))
    evidence.update(label=True,helpful=helpful,winner=winner,loser=loser)
    cols={k:np.asarray(u,dtype=t)for k,u,t in zip(('packed_grid','geometry','local','winner','prior','weight','loser'),
            zip(*out,strict=True),('u1','i2','f4','i4','f4','f4','i4'),strict=True)}
    return evidence,cols
def make(arm):
    first=refused()
    src=SIDESET/arm
    included=read(src/'result.json')
    paths=[src/'result.json',src/'native-states.npz',*[p for p in (src/'tasks').iterdir()if p.suffix in ('.npz','.json')]]
    original=side112.own_input
    with patch.object(side112,'SIDESET',SAFE_SIDE),patch.object(side112,'own_input',lambda r,a,fs:original(r,a,fs+paths)):
        root,home,reg,spec,ctx,pilot,opened=prepare_side(arm)
    require(spec['refused']==first and digest(src/'result.json')==first['result'],'wrong refusal')
    require(set(included['cases'])==set(ctx['pool']),'coverage')
    cols=defaultdict(list);parents=[];seen=[];cases={};stats=Counter();added=Counter()
    for k in sorted(ctx['pool']):
        f=src/'tasks'/(k+'.json')
        require(digest(f)==included['cases'][k],'source')
        origin=read(f);z=None
        if origin.get('withheld'):
            seen.append(k)
            row,z=one(k,ctx,origin)
            added.update(reexamined=1,cases=row['step'] is not None,labels=row['label'])
            if row['label']:added.update(helpful=row['helpful'],protective=not row['helpful'])
        else:
            row=dict(origin)
            if 'file'in origin:
                require(digest(f.with_suffix('.npz'))==origin['file'],'inherited label')
                with np.load(f.with_suffix('.npz'),allow_pickle=False)as data:z={name_:data[name_]for name_ in data.files}
        if z is not None:
            data=save_np(home/'tasks'/(k+'.npz'),z)
            row.update(file=data)
            parents.append(dict(task=k,family=row['family'],helpful=row['helpful'],step=row['step']))
            stats.update(helpful=row['helpful'],protective=not row['helpful'])
            for name_,v in z.items():cols[name_].append(v)
        cases[k]=save(home/'tasks'/(k+'.json'),row)
    require(seen==included['withheld'] and len(parents)==len(included['parents'])+added['labels'],'no lost teachers')
    helpful=[p for p in parents if p['helpful']];ext=sum(p['task']not in pilot for p in helpful);families=len({p['family']for p in helpful})
    gate=len(helpful)>=45 and families>=6 and ext>=15 and stats['protective']>=8
    encoded=save_np(home/'native-states.npz',{k:np.concatenate(s)for k,s in cols.items()})
    result=save(home/'result.json',dict(parents=parents,cases=cases,stats=stats,extension=ext,families=families,withheld=seen,
                 file=encoded,extra=added,eligible_fixed_pilot=False,eligible_alternative=gate))
    summary=dict(registration=reg,result=result,stats=stats,extra=added,gate=gate,extension=ext,families=families)
    save(home/'read-set.json',sorted(opened));wait_peer(root,arm,'complete',summary)
    save(home/'done.json',summary)
    print(arm,summary)
    require(gate,'insufficient direct supervision')
def issue(arm):
    with patch.object(student,'SIDESET',SAFE_SIDE),patch.object(student,'STUDENT_CODE',student.STUDENT_CODE+GCODE):
        if arm=='run':
            ok=read(SAFE_SIDE/'verified.json')
            require(ok['registration']==digest(SAFE_SIDE/'registration.json') and ok['gate'],'proof')
            student.register_student('S38');run_pair(Path(__file__),LEARN/'S38',['teach'])
        else:student.teach('S38',arm)
if __name__=='__main__':
    phase,mode=sys.argv[1:3]
    if phase=='build':
        if mode=='run':plan();run_pair(Path(__file__),SAFE_SIDE,['build'])
        else:make(mode)
    elif phase=='teach':issue(mode)
    else:raise ValueError(phase)
