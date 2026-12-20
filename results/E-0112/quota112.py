"""H-26. Preserve refusal of the equal family sample. Try fixed-size, capped quotas on own successes only."""
import scope112
from outlets112 import *
import outlets112 as launch,walkproof112 as motion
import ast,collections
HERE=Path(__file__)
TEST=X/'checks/suffix-quota'/digest(HERE)[:10]
ORIG=F/'native_suffix_probe.py'
PROOF=X/'checks/suffix'/digest(Path(launch.__file__))[:10]
TARGET=X/'suffix-balanced'
def original(tasks,best):
    # Execute only historical selection; no path lookup and no policy I/O.
    body=next(x for x in ast.parse(ORIG.read_text('utf-8-sig')).body if getattr(x,'name','')=='main').body
    snippet=[s for s in body if 55<=s.lineno<=62]
    require(len(snippet)==5 and isinstance(snippet[-1],ast.Assert),'expression drift')
    ctx=dict(random=random,defaultdict=defaultdict,best=best,tasks=tasks)
    exec(compile(ast.Module(snippet,type_ignores=[]),str(ORIG),'exec'),ctx)
    return ctx['ids']
def distribute(groups):
    require(len(groups)==10 and sum(map(len,groups.values()))>=80,'under 80 unique maps')
    items=[];by={};extra=[]
    for f,ts in sorted(groups.items()):
        require(len(set(ts))==len(ts),'duplicate')
        gen=random.Random('E103-native-suffix/'+f)
        v=gen.sample(sorted(ts),min(8,len(ts)))
        by[f]=v;items.extend(v)
    while len(items)<80:
        n=len(items)
        f=min((k for k in by if len(by[k])<len(groups[k])),key=lambda k:(len(by[k]),sha(pack(['H26',n,k])),k))
        z=min(set(groups[f])-set(by[f]),key=lambda k:(sha(pack(['H26-map',n,k])),k))
        items.append(z);by[f].append(z);extra.append(z)
    require(len(items)==len(set(items))==80,'uniqueness')
    return dict(order=items,extras=extra,cap=80-len(extra),quota={k:len(v)for k,v in by.items()})
def classify(table,best):
    groups={k:[] for k in sorted({v['family'] for v in table.values()})}
    for t,b in best.items():
        require(b['success'] and b['steps']==len(b['commands']) and b['family']==table[t]['family'],'success')
        if b['steps']>32:groups[b['family']].append(t)
    return groups
def challenge():
    f={str(i):[str(i)+'-'+str(v)for v in range(8)]for i in range(10)}
    even=distribute(f);require(even['cap']==80,'unnecessary change')
    small=dict(f);small['0']=small['0'][1:]
    try:distribute(small)
    except ValueError:pass
    else:raise ValueError('79 accepted')
    tight=dict(small);tight['9']=tight['9']+['spare']
    single=distribute(tight)
    require(len(single['extras'])==1 and single['extras'][0] in tight['9'] and
            set(single['order'])==set().union(*tight.values()),'one slot')
    many={k:v+['add-'+k,'extra-'+k]for k,v in tight.items()};many['0']=[]
    d=distribute(many);require(d==distribute(dict(reversed(list(many.items())))) and len(d['extras'])==8,'stable allocation')
    return dict(exact=even,one=distribute(tight),eight=d,shortage=True)
def check():
    cpu_only();reg=read(FRESH/'registration.json');require((FRESH/'STOP').is_file()and not (FRESH/'verified.json').exists(),'failed registration')
    control=read(PROOF/'result.json');require(digest(PROOF/'result.json')==read(PROOF/'verified.json')['proof'],'old gate')
    tests=challenge();evidence={};failure={}
    maps=motion.curriculum();table=native_input(maps['family']['native'])
    require(len(table)==960,'train scope')
    reg0=pin(TEST,dict(refusal=digest(FRESH/'registration.json'),record=digest(FRESH/'STOP'),source=reg['spec']['source'],
            published=read(PACKED/'verified.json')['detail']['data'],tests=tests),
            [ORIG,HERE,Path(motion.__file__),X/'lengths112.py',Path(launch.__file__),PROOF/'verified.json',PROOF/'result.json',
             OLD/'selected.z',PACKED/'verified.json',FRESH/'registration.json',FRESH/'STOP'])
    for s in ('archive','A','B'):
        best=unpack_controls(OLD)['native'] if s=='archive' else small_bank(s)['native']
        actual={}
        for t,b in best.items():
            r=table[t];g=motion.Arena(r);d=g.distance();h=g.least(d)
            motion.audit(g,b,(d,h))
            require(b['success'] and r['task_id']==t,'physical')
            actual[t]=(b['steps'],d,h)
        g=classify(table,best)
        result=distribute(g)
        if s=='archive':
            require(original(table,best)==pick_suffix(table,best)==control['selected']==result['order'],'historic 80')
        else:
            require(reg['spec']['source']==digest(PACKED/s/'selected.z'),'current receipt')
            try:original(table,best)
            except ValueError as ex:msg=str(ex)
            else:raise ValueError('no historical failure')
            try:pick_suffix(table,best)
            except ValueError as ex:strict=str(ex)
            else:raise ValueError('no strict failure')
            log,=list(FRESH.glob(s+'-*.log'))
            require(strict in log.read_text('utf-8-sig') and len(result['extras'])>0,'unrelated rejection')
            failure[s]=dict(original=msg,guard=strict,log=digest(log))
        evidence[s]=dict(capacity={f:len(v)for f,v in g.items()},physical=save(TEST/(s+'.json'),actual),result=result,
            n=len(actual),available=sum(map(len,g.values())))
    require(evidence['A']==evidence['B'],'calibration arms')
    save(TEST/'verified.json',dict(registration=reg0,data=evidence,failures=failure))
    print(name(TEST),{k:(v['capacity'],v['result']['quota'])for k,v in evidence.items()if k!='B'})
def plan():
    e=read(TEST/'verified.json')
    require(e['registration']==digest(TEST/'registration.json') and (FRESH/'STOP').exists()and
            set(e['failures'])=={'A','B'},'precondition')
    spec=read(FRESH/'registration.json')['spec']
    require(pair_input(PARENT25)==spec['teacher'] and e['data']['A']==e['data']['B'],'same starting point')
    spec={k:v for k,v in spec.items() if k not in ('archive','device')}
    spec.update(diagnostic=True,original_quota_eligible=False,rejection=digest(TEST/'verified.json'),
        allocation='up to 8 per family first, then least-filled eligible family, SHA256 ties. No duplicate or old map. Keep gate, cost, trials and seeds.',
        fixed=sha(pack(e['data']['A']['result'])))
    paired_register(TARGET,spec,[*F_CODE,HERE,TEST/'verified.json',TEST/'registration.json',FRESH/'registration.json',FRESH/'STOP'])
def worker(s):
    setup();reg,spec=registered_spec(TARGET)
    opened=own_input(TARGET,s,[*packed_parent(PARENT25,s),*layout_files(s),*decision_files(s),*peer_inputs(TARGET,['complete'])])
    m,st,_,_=source_receipt(PARENT25,s);maps,pr=bundle(LAYOUT,s)
    best=small_bank(s)['native'];table=native_input(maps['family']['native'])
    require(receipt(m)==spec['teacher'] and pr['raw']==spec['layout'] and spec['source']==digest(PACKED/s/'selected.z'),'binding')
    chosen=distribute(classify(table,best));require(sha(pack(chosen))==spec['fixed'],'allocation')
    with patch.object(launch,'pick_suffix',lambda *_:chosen['order']):
        report=suffixes(TARGET/s,st['net'],table,best)
    save(TARGET/s/'read-set.json',sorted(opened))
    close(TARGET,s,reg,dict(**report,allocation=chosen),dict(eligible=report['eligible'],counts=report['counts'],original_quota=False))
def audit():
    cpu_only()
    spec=read(TARGET/'registration.json')['spec'];records={}
    for s in 'AB':
        data,info=bundle(TARGET,s)
        require(digest(TARGET/s/'cases.z')==data['all']and sha(pack(data['allocation']))==spec['fixed'],'evidence')
        cases=json.loads(zlib.decompress((TARGET/s/'cases.z').read_bytes()))
        table=native_input(bundle(LAYOUT,s)[0]['family']['native']);best=small_bank(s)['native'];chosen=distribute(classify(table,best))
        require(data['selected']==chosen['order'] and len(cases)==400,'design')
        report={}
        for group,ids in [('all',chosen['order']),('capped',chosen['order'][:chosen['cap']]),('added',chosen['extras'])]:
            metrics={}
            for b in (2,8,16,32,0):
                totals=Counter()
                for t in ids:
                    trial=cases[str(b)+'/'+t];r=trial['rides'];prefix=trial['prefix']
                    require(prefix==(best[t]['commands'][:-b]if b else '') and len(r)==5,'prefix')
                    arena=motion.Arena(table[t]);d=arena.distance();h=arena.least(d)
                    for ride in r:
                        require(ride['commands'].startswith(prefix)and ride['steps']>len(prefix),'preload')
                        motion.audit(arena,ride,(d,h))
                    n=sum(v['success']for v in r[1:])
                    totals.update(maps=1,greedy=r[0]['success'],sampled=n,mixed=int(0<n<4),all_failed=int(n==0),
                        physical_commands=sum(v['steps']for v in r),prefilled_commands=5*len(prefix))
                metrics[str(b)]=dict(totals)
            yes=[b for b in (8,16,32) if metrics[str(b)]['mixed']>=8 and metrics[str(b)]['greedy']>metrics['0']['greedy']]
            if group=='all':
                require(metrics==data['counts'] and yes==data['eligible']==info['detail']['eligible'],'measured support')
            report[group]=dict(counts=metrics,passes_thresholds=yes)
        records[s]=report
    require(records['A']==records['B'],'paired calibration')
    ok=records['A']['all']['passes_thresholds']
    dest=TEST/'live.json'
    save(dest,dict(calibration=digest(TARGET/'verified.json'),registration=digest(TARGET/'registration.json'),
               refusal=digest(TEST/'verified.json'),slices=records['A'],allowed=ok,original_quota=False))
    print(name(dest),{k:v['passes_thresholds']for k,v in records['A'].items()})
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='check':check()
    elif mode=='audit':audit()
    elif mode=='run':plan();run_pair(HERE,TARGET,['worker'])
    elif mode=='worker':worker(sys.argv[2])
    else:raise ValueError(mode)
