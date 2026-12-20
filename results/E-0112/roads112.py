"""Reconstruct the six geometry/first-action controls. No access to historical probes or held data."""
from outlets112 import *
import tempfile
ROAD=X/'roads'
BANDS=frontier.BANDS
ROAD_CODE=F_CODE+[Path(__file__),*[F/(k+'.py') for k in ('parent_course','parent_tasks','geodesic_risk','endpoint_data','endpoint_course',
                                    'endpoint_probe','action_returns','decision_course')]]
KINDS=['parent','endpoint','decision']
def program(kind):
    require(kind in KINDS,'kind')
    data={a:l for a,l in classes().items() if l[0]['course'].startswith(kind+'-')}
    require(len(data)==2,'pair')
    return data
def template():
    ns=dict(GEOM,json=json,dataclass=dataclasses.dataclass,register_row=history112.register_row,encode=observation,batch=batch,np=np,update=objectives.update,BANDS=BANDS)
    for k,names in [('geodesic_risk','shortest_routes'),('endpoint_data','relocate physical matched'),('parent_course','first_unfinished ParentSchedule'),
                 ('endpoint_course','EndpointSchedule'),('decision_course','DecisionSchedule DecisionRide choose panel decision_loss fit'),
                 ('action_returns','cases evaluate')]:
        registered(k+'.py',names,ns)
    return ns
def parents(family):
    ns=template()
    table=defaultdict(dict)
    for band,rows in family.items():
        for r in rows:table[r['geometry']][band]=r
    candidates=defaultdict(list);rejected=Counter()
    for geom,pool in sorted(table.items()):
        if set(pool)!=set(BANDS):
            rejected['missing_band']+=1;continue
        rows=[pool[b] for b in BANDS]
        if rows[-1]['feasible_length']<=rows[-2]['feasible_length']:
            rejected['native_not_farther']+=1;continue
        types=[]
        for r in reversed(rows):
            category=ns['shortest_routes'](r)
            if category not in ('all_safe_service_required','all_safe_no_service_needed'):break
            types.append(category)
        if len(types)!=len(BANDS):
            rejected['resource_choice_or_detour']+=1;continue
        native=rows[-1]
        require(all(r['fuel']==native['fuel'] and r['health']==native['health'] and 'train' in r['name'] for r in rows),'stock')
        candidates[native['family']].append(dict(parent=geom,tasks=[r['task_id'] for r in rows],lengths=[r['feasible_length'] for r in rows],service=types[::-1]))
    width=min(12,min(map(len,candidates.values())))
    selected={f:random.Random('E103-independent-frontier/'+f).sample(group,width) for f,group in sorted(candidates.items())}
    ids=[tid for group in selected.values() for case in group for tid in case['tasks']]
    require(len(ids)==len(set(ids))==len(BANDS)*10*width and width>=2,'120 parents')
    return dict(width=width,selected=selected,available={f:len(g) for f,g in sorted(candidates.items())},rejected=dict(rejected))
def endpairs(family,selected):
    ns=template()
    table=native_input(family['native'])
    candidates={f:[] for f in selected}
    for f,items in selected.items():
        for case in items:
            r=table[case['tasks'][-1]]
            v=ns['matched'](r)
            if v:candidates[f].append((r,*v))
    width=min(map(len,candidates.values()));require(width>=2,'geometry')
    bank=dict(prefix=[],suffix=[])
    schedule={};witness={}
    for f,group in candidates.items():
        schedule[f]=[]
        for row,pairs,route in random.Random('E103-endpoint-balance/'+f).sample(group,width):
            ids={side:[] for side in bank}
            for pair in pairs:
                for side,r in zip(bank,pair,strict=True):
                    bank[side].append(r);ids[side].append(r['task_id'])
            schedule[f].append(dict(parent=row['geometry'],native=row['task_id'],**ids))
            witness[row['task_id']]=dict(route=route,lengths=[p['feasible_length'] for p,s in pairs])
    require(len({r['task_id'] for side in bank.values() for r in side})==width*100,'pair size')
    return dict(width=width,parents=schedule,available={f:len(g) for f,g in candidates.items()},witness=witness,bank=bank)
class Stream:
    def __init__(self,tape,parts=()):self.tape=tape;self.parts=parts
    def __truediv__(self,v):return Stream(self.tape,self.parts+(v,))
    def open(self,encoding):
        require(self.parts==('runs',FAM+'-r2','groups.jsonl'),'unregistered dependency')
        return io.StringIO(self.tape)
def choice_set(family,goals,tape,width):
    ns=template()
    index={k:dict(task=v['parent']) for k,v in goals['best'].items()}
    entries={X/'native/train.json':family,X/'maps/train.json':goals['bank'],X/'maps/sources.json':index}
    ns.update(HERE=Stream(tape.decode('utf-8')),SOURCE=FAM+'-r2',FOLDER=X/'native',MAPS=X/'maps',read=entries.__getitem__)
    pair=ns['cases'](width)
    for r,c in pair:require(c['source_group']==goals['first'][c['parent']],'decision prefix')
    return pair
def old_choices():
    family=read(CASES)
    goals=unpack_controls(OLD)['goals']
    target=max(goals['first'].values())
    first=list(itertools.islice(historical_tape(FAM+'-r2',720896),target))
    require(len(first)==target,'tape')
    return family,goals,tape_text(first)
def historical_inputs(kind,base=None):
    if kind=='decision':
        inp=old_choices();cases=choice_set(*inp,18)
        rows=[c for r,c in cases]
        require(rows==read(F/'action-returns/training-cases.json')['cases'],'cases')
        pilot=choice_set(*inp,6)
        require([c for _,c in pilot]==read(F/'action-returns/probe-registration.json')['cases'],'pilot')
        return dict(cases=rows,rows={c['id']:r for r,c in cases},pilot=pilot)
    a=base or parents(read(CASES))
    ref=read(F/'parent-course/tasks.json')
    require(all(v==ref[k] for k,v in a.items()),'parent catalog')
    if kind=='parent':return a
    b=endpairs(read(CASES),a['selected'])
    ref=read(F/'endpoint-course/tasks.json')
    for k,v in b.items():
        if k in ('witness','bank'):
            real='witness' if k=='witness' else 'train'
            file=F/'endpoint-course'/(real+'.json')
            require(digest(file)==ref[real],'endpoint proof '+real)
            expected=read(file)
        else:expected=ref[k]
        require(json.loads(pack(v))==expected,'endpoint '+k)
    return b
def roads(kind,c,maps,add):
    ns=template();ns.update(OUT=X/'unused',read=lambda p:add)
    base=maps['base'].copy()
    if kind!='decision':base.update(maps['family'])
    if kind=='endpoint':base.update(add['bank'])
    q=ns[kind.capitalize()+'Schedule'](base,c['seed'])
    return q,(add['rows'] if kind=='decision' else rows_of(base)),ns
def newlevels(net,selected,rows):
    ids=[('parent',tid) for group in selected.values() for p in group for tid in p['tasks']]
    tape=assess_train(net,rows,ids)
    won={r['name']:r['status']=='SUCCESS' for r in tape}
    require(len(tape)==len(won)==len(ids)==720 and {rows[t]['name'] for _,t in ids}==set(won),'parent rides')
    levels={}
    for group in selected.values():
        for p in group:
            flags=[won[rows[t]['name']] for t in p['tasks']]
            levels[p['parent']]=next((i for i,f in enumerate(flags) if not f),len(flags)-1)
    return dict(first_unfinished=levels,by_level=dict(Counter(BANDS[i] for i in levels.values())),wins=sum(won.values()),tape=tape)
def open_road(q,c,kind,levels):
    if kind=='parent':
        require(levels.keys()==q.tasks.keys(),'first unfinished')
        q.levels=levels;q.adaptive=c['course']=='parent-frontier'
    if kind=='endpoint':q.begin_block(c)
def check_roads():
    cpu_only();report={}
    maps=dict(base=read(F/'train-pools.json'),family=read(CASES))
    parent=historical_inputs('parent')
    for kind in KINDS:
        add=parent if kind=='parent' else historical_inputs(kind,parent)
        for a,cfgs in program(kind).items():
            q,rows,ns=roads(kind,cfgs[0],maps,add)
            it=historical_tape(a,cfgs[-1]['budget'])
            total=0;prefix=0
            if kind=='decision':table={z['id']:z for z in add['cases']}
            for c in cfgs:
                levels=None
                if kind=='parent':
                    f=F/'parent-course/decisions'/c['levels_file']
                    require(digest(f)==c['levels_sha'],'reference decisions')
                    levels=read(f)['first_unfinished']
                open_road(q,c,kind,levels)
                while total<c['budget']:
                    r=next(it);check_issue(q,r,c,kind)
                    require(r['group']==q.i and r['task'] in rows,'issuance')
                    if kind=='decision':
                        t=table[r['task']]['prefix'];prefix+=32*len(t)
                        require(all(u['commands'].startswith(t) for u in r['rides']),'source prefix')
                        if c['course']=='decision-eight':
                            require([u['commands'][len(t)] for u in r['rides']]==list('01234567'*4),'first action')
                    total=r['commands']
            report[a]=dict(draws=q.i,commands=total,inputs=sha(encode_material(add)),prefix=prefix,issued=len(rows))
            print(a,report[a],flush=True)
    save(X/'checks'/('roads-'+digest(Path(__file__))[:10]+'.json'),report)
def decision_gate(net,items):
    ns=template();counts=defaultdict(lambda:defaultdict(float));all_cases=[]
    for row,c in items:
        old,records=ns['evaluate'](net,row,c,4,103222,'cpu')
        all_cases.append(dict(case=c,old_logp=old,records=records))
        old=np.asarray(old)
        rewards=np.array([r['actual_return'] for r in records]).reshape(4,8)
        greedy=int(old.argmax());s=counts[c['kind']]
        s['states']+=1;s['rides']+=len(records);s['commands']+=sum(r['steps'] for r in records)
        for train,test in ((rewards[:2],rewards[2:]),(rewards[2:],rewards[:2])):
            means=train.mean(0)
            win=max(range(8),key=lambda i:(means[i],old[i]))
            s['changed']+=int(greedy!=win);s['comparisons']+=len(test)
            for tag,j in (('selected',win),('old',greedy)):
                s[tag+'_wins']+=int((test[:,j]>0).sum())
                s[tag+'_returns']+=float(test[:,j].sum())
    gate=all(sum(c['selected_'+k]-c['old_'+k] for c in counts.values())>0 for k in ('wins','returns'))
    return dict(by_kind=counts,gate=gate),all_cases
def endpoint_gate(net,add,native,prior):
    rides=pair_env().rides
    parents=[p for group in add['parents'].values() for p in group]
    n=len(parents);wins={r['name']:r['success'] for r in prior}
    base=sum(wins[native[p['native']]['name']] for p in parents)
    all_cases={};scores={}
    for side,rows in add['bank'].items():
        names={r['task_id']:r['name'] for r in rows}
        levels={names[tid]:BANDS[i] for p in parents for i,tid in enumerate(p[side])}
        data=[]
        for i in range(0,len(rows),32):data.extend(rides(net,[course.enriched(r) for r in rows[i:i+32]],0.,95002))
        require(len(data)==len(rows) and len({r['name'] for r in data})==n*5,'all matched tasks')
        scores[side]=Counter(levels[r['name']] for r in data if r['success'])
        scores[side]['native']=base;all_cases[side]=data
    gate=all(v['d2']/n>=.80 and (v['d2']-base)/n>=.35 for v in scores.values())
    return dict(n=n,wins=scores,gate=gate),all_cases
def historical_gate(kind):
    cpu_only()
    root=X/'checks/roads-gates'/kind/digest(Path(__file__))[:10]
    p=F/('endpoint-course' if kind=='endpoint' else 'action-returns')/'probe-result.json'
    pin(root,dict(code=digest(Path(__file__)),actor=digest(checked_index()['B12']),kind=kind),[p,CASES,*ROAD_CODE])
    net=mknet(archival('B12'));add=historical_inputs(kind)
    if kind=='endpoint':
        prior=read(F/'baselines/grpo-95002/parent-train/rides.json')
        result,tape=endpoint_gate(net,add,native_input(read(CASES)['native']),prior)
    else:result,tape=decision_gate(net,add['pilot'])
    ref=read(p)
    save(root/'tapes.z',zlib.compress(pack(tape),3));save(root/'result.json',result)
    print(result,flush=True)
    require(all(v==ref[k] for k,v in result.items()),'pilot differs')
    save(root/'verified.json',dict(result=digest(root/'result.json'),tape=digest(root/'tapes.z')))
if __name__=='__main__':
    if sys.argv[1]=='control':check_roads()
    else:historical_gate(sys.argv[1])
