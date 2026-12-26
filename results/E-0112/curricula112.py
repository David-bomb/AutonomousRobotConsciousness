from stream112 import *
import collections
from maze.grid import destination,wave
from maze.interface import Move
from detours import detour
from service_course import task as side_branch
import detours,service_course
GEOM=dict(Schedule=Schedule,course=course,Move=Move,destination=destination,wave=wave,Counter=Counter,defaultdict=defaultdict,random=random,
          detour=detour,shape=shape,identity=identity,side_branch=side_branch,deque=collections.deque,torch=torch)
for file,defs in [('linked_inventory','agenda'),('linked_pairs','candidate'),('rotation_probe','transformed'),('service_bridge','inline'),
                  ('extension','ServiceSchedule ObstacleSchedule'),('conditional_exploration','after_bump')]:
    registered(file+'.py',defs,GEOM)
MAPS=['linked_inventory','linked_pairs','linked_course','rotation_probe','build_rotations','service_bridge','obstacle_bridge',
      'extension','conditional_exploration','direction_course','retention_course']
COURSE_CODE=SOURCE_CODE+[Path(detours.__file__),Path(service_course.__file__),Path(__file__)]+[F/(n+'.py') for n in MAPS]
def produce(label,base):
    # Extract the pure construction algorithm. Stop before any historical writes.
    source=F/(label.replace('-','_')+'.py')
    body=next(x for x in ast.parse(source.read_text('utf-8-sig')).body if getattr(x,'name','')=='prepare').body
    require(all(isinstance(x,ast.Assign) for x in body[:2]) and body[1].targets[0].id=='banned','legacy loader')
    k=next(i for i,v in enumerate(body) if isinstance(v,ast.Assign) and getattr(v.targets[0],'id',None)=='folder')
    chunk=ast.Module(body[2:k],[])
    require(not any(isinstance(n,ast.Name) and n.id in ('HERE','read','register','digest') or isinstance(n,ast.Attribute) and n.attr in ('bank','register') for n in ast.walk(chunk)),'unexpected I/O')
    space=dict(GEOM,data=base,rows=base['6'],banned={shape(v['grid']) for v in course.assess_rows('dev')})
    exec(compile(chunk,str(source),'exec'),space)
    got=space['release' if label=='service-bridge' else 'banks']
    require(all(len(v)>0 for v in got.values()),'no data')
    return got
def pair_tasks(family):
    bygeom={k:{r['geometry']:r for r in rows} for k,rows in family.items()}
    levels=['d8','d16','d32','native'];candidates={}
    for lo,hi in zip(levels,levels[1:]):
        families=defaultdict(list)
        for g in sorted(bygeom[lo].keys() & bygeom[hi].keys()):
            a,b=(bygeom[k][g] for k in (lo,hi))
            require((a['fuel'],a['health'])==(b['fuel'],b['health']),'inconsistent resources')
            pair=GEOM['candidate'](a,b)
            if pair:families[a['family']].append(pair)
        candidates[lo+'-'+hi]=dict(families)
    width=min(12,min(len(v) for rows in candidates.values() for v in rows.values()))
    require(width>=2 and not width%2 and all(len(q)==10 for q in candidates.values()),'paired deck')
    schedule={}
    for band,rows in candidates.items():
        schedule[band]={f:[dict(inner=r['inner'],outer=r['outer']) for r in random.Random('E103-linked/'+band+f).sample(rows[f],width)] for f in sorted(rows)}
    return dict(pairs=schedule,width=width)
def rotations(family,labels):
    source={r['task_id']:r for items in family.values() for r in items if r['task_id'] in labels}
    require(len(source)==720,'rotation cohort')
    ix={};bank={}
    for key,v in source.items():
        tags=[]
        for mirror in (False,True):
            for turns in range(4):
                t=GEOM['transformed'](v,turns,mirror);tid=identity(t)
                require(t['geometry']==shape(t['grid']) and max(len(t['grid']),len(t['grid'][0]))<=64 and
                    course.CourseRide(t).shortest==v['feasible_length'],'rotation changed solution')
                if tid==key:t=v
                bank.setdefault(tid,dict(t,task_id=tid));tags.append(tid)
        require(tags[0]==key,'rotation zero')
        ix[key]=tags
    return {'rotations':list(bank.values())},ix
def geometry(base,fam,ids):
    labels={v for b,v in ids}
    extra={kind:produce(kind,base) for kind in ('service-bridge','obstacle-bridge')}
    extra['linked']=pair_tasks(fam)
    extra['rotations'],extra['rotation-index']=rotations(fam,labels)
    return extra
def sizes(extra):
    return {k:{n:len(r) for n,r in extra[k].items()} for k in ('rotations','service-bridge','obstacle-bridge')}|dict(linked=extra['linked']['width'],rotation_parents=len(extra['rotation-index']))
def check():
    setup();reg=read(X/'checks/training-ids.json')
    base=read(F/'train-pools.json');fam=read(F/'family-frontier/train.json')
    require(sha(pack(base))==reg['base'] and sha(pack(fam))==reg['front'],'pool')
    keys=reg['retry']
    extra=geometry(base,fam,keys)
    for k in ['service-bridge','obstacle-bridge','rotations','rotation-index','linked']:
        folder=F/('direction-course' if k.startswith('rotat') else 'linked-course' if k=='linked' else k)
        data=read(folder/('index.json' if k=='rotation-index' else 'tasks.json' if k=='linked' else 'train.json'))
        want=extra[k]
        print(k,sha(pack(want))[:12],flush=True)
        for t,v in want.items():require(pack(v)==pack(data[t]),('mismatch',k,t))
    print('geometry',sizes(extra),flush=True)
    save(X/'checks'/('geometry-'+digest(Path(__file__))[:10]+'.json'),dict(counts=sizes(extra),code=seal_code(COURSE_CODE),sha={k:sha(pack(v)) for k,v in extra.items()}))
if __name__=='__main__':check()
