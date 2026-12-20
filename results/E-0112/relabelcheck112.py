"""Independent check of every first quartet, physical target and originating command under H-19."""
from proofsources112 import *
import math,gatecheck112 as ge
from maze.environment import Status
from maze.interface import Move
from maze.grid import wave
R=X/'checks/relabel'/digest(Path(__file__))[:10]
SOURCE='grpo-g4-grpo-s95002-family-fixed-r2-720896'
def reward(n,d):
    x=max(0,n-d)/max(2,d/2)
    a=.15/(math.log(2)+1+math.expm1(3)/2)
    if x<=1:return 1-a*math.log1p(x)
    if x<=3:return 1-a*(math.log(2)+(x-1)/2)
    if x>=6:return 1-.15
    return 1-a*(math.log(2)+1+math.expm1(x-3)/2)
def replay(row,actions,rec=None):
    env=ge.env_of(row)
    path={};bumps=0
    for i,c in enumerate(actions,1):
        require(env.status==Status.RUNNING,'late command')
        env.step(tuple(Move)[int(c)])
        path.setdefault(env.position,i)
        bumps+=not env.moved
    success=env.status==Status.SUCCESS
    require(env.status!=Status.RUNNING,'ended too early')
    gain=reward(env.steps,row['feasible_length']) if success else 0.
    if rec is not None:
        require((rec['name'],rec['status'],rec['steps'],rec['shortest'],rec['bumps'],rec['refuels'],rec['repairs'],rec['actual_return'],rec['success'])==
                (row['name'],env.status.name,env.steps,row['feasible_length'],bumps,env.refuels,env.repairs,gain,int(success)),'physical record')
    else:require(success,'failed positive')
    return path,gain
def verify(phase):
    complete=phase=='full'
    require(phase in ('full','nominal'),'phase')
    material,proof=ge.paired(X/'layout')
    ids={r['task_id']:r for r in material['family']['native']}
    q,m,b,_=tandem(X/'head',SOURCE)
    source=read(X/'checks/coverage/8ff4140918/verified.json')
    require(q==source['source'] and len(ids)==960,'source')
    real_groups=len(b.splitlines())
    parent=b
    if complete:
        q,m,b,_=tandem(X/'extra-coverage','last-missing')
        require(m['identity']['parent']==source['source']['key'] and b.startswith(parent),'continuation')
    first={};first_index={};steps=updates=0
    for j,g in enumerate(map(json.loads,b.splitlines()),1):
        require(g['group']==j and len(g['rides'])==4,'group')
        steps+=sum(r['steps']for r in g['rides'])
        updates+=g['applied']
        require(g['updates']==updates and g['commands']==steps,'progress')
        if g['task'] in ids:
            first.setdefault(g['task'],g)
            first_index.setdefault(g['task'],j)
    require(steps==m['end']['commands'] and updates==m['end']['updates'],'end')
    require({k:v for k,v in first_index.items()if v<=real_groups}==source['actual']['first'],'initial')
    if complete:require(len(first)==960 and max(first_index.values())==j,'not minimal')
    else:require(len(first)==850 and j==4020,'known cutoff')
    counts={s:collections.Counter()for s in ('nominal','added')}
    records={};where={}
    for task,g in first.items():
        r=ids[task];paths=[]
        bucket='nominal' if g['group']<=real_groups else 'added'
        t=counts[bucket]
        where[task]=bucket
        t.update(maps=1,solved=bool(g['wins']))
        for rec in g['rides']:
            p,a=replay(r,rec['commands'],rec)
            paths.append(p)
            t.update(rides=1,wins=int(a>0),attempts=rec['steps'],bumps=rec['bumps'])
        require(sum(int(t['success'])for t in g['rides'])==g['wins'],'wins')
        records[task]=paths
    evidence=dict(base=source['source']['key'],layout=proof['raw'],proof=q,groups=j,updates=updates,commands=steps,counts=counts,first_sha=sha(pack(first_index)))
    if complete:
        sets,info=ge.paired(X/'nominal-goals')
        require(info==read(X/'nominal-goals/verified.json'),'certified goals')
        for lab in ('nominal','complete'):
            obj=sets[lab]
            require(obj['first']==(first_index if lab=='complete' else source['actual']['first']),'goal lineage')
            goals={r['task_id']:r for rows in obj['bank'].values() for r in rows}
            require(set(goals)==set(obj['best'])==set(obj['sources']),'inventory')
            if lab=='nominal':continue
            families=collections.defaultdict(collections.Counter)
            for tid,row in goals.items():
                origin=obj['sources'][tid];picked=obj['best'][tid];task=origin['task']
                g=first[task];raw=ids[task];paths=records[task]
                env=ge.env_of(row);target=env.level.goal
                require(origin['group']==picked['group']==g['group'] and picked['parent']==task,'quartet')
                src=g['rides'][origin['ride']]
                require(not src['success'] and paths[origin['ride']][target]==origin['first_hit'] and
                        src['commands'][:origin['first_hit']]==origin['audit_commands'],'failed path')
                require(all(row[k]==raw[k]for k in ('fuel','health','geometry','family')),'resources')
                require([line.replace('B','.')for line in row['grid']]==[line.replace('B','.')for line in raw['grid']],'grid')
                dist=next(d for p,d,_ in wave(env.level.grid,[env.position])if p==target)
                require(dist==row['feasible_length']==origin['geometric'],'distance')
                n,i=min((p[target],i)for i,p in enumerate(paths)if target in p)
                cmds=g['rides'][i]['commands'][:n]
                require(picked['ride']==i and cmds==picked['commands'],'ranking')
                require(replay(row,cmds)[1]==picked['actual_return'],'gain')
                t=counts[where[task]]
                t.update(goals=1,atypical=int(origin['off_geodesic']),actions=n,changed_member=int(i!=origin['ride']))
                families[raw['family']][where[task]]+=1
                if where[task]=='nominal':
                    require(sets['nominal']['best'][tid]==picked and sets['nominal']['sources'][tid]==origin,'replacement')
            require(len(sets['nominal']['best'])==counts['nominal']['goals'] and
                    counts['added']['goals']==sets['increment']['added'],'additions')
            evidence.update(families=families,goal_receipt=info['raw'])
        previous=read(R/'nominal.json')
        require(all(counts['nominal'][k]==v for k,v in previous['counts']['nominal'].items()),'nominal drift')
    save(R/(phase+'.json'),evidence)
    print(name(R),phase,steps,updates,counts,flush=True)
if __name__=='__main__':verify(sys.argv[1])
