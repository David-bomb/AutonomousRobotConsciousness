"""Independent physical and accounting checks for H-07/H-19. No policy selection or evaluation."""
from rollout112 import *
import walkproof112 as motion
import quota112
HERE=Path(__file__);BASE=X/'checks/training-examples'/digest(HERE)[:10]
def goals():
    tag=pin(BASE/'goals',dict(rule='Check geometric and resource minima separately. Never enforce 1865 live.'),
            [HERE,F/'service_achieved_goals.py',Path(motion.__file__),X/'lengths112.py',OLD/'verified.json',PACKED/'verified.json'])
    out={};ids={}
    for s in ('archive','A','B'):
        home=OLD if s=='archive' else PACKED/s
        src=unpack_controls(home) if s=='archive' else small_bank(s)
        bank=src['goals']['bank'];flat=[r for group in bank.values() for r in group]
        proof=read(OLD/'verified.json')['goal']if s=='archive' else read(PACKED/'verified.json')['detail']['goal']
        seen={};counts=Counter()
        for r in flat:
            t=r['task_id']
            require(t not in seen,'duplicate goal')
            g=motion.Arena(r);d=g.distance();h=g.least(d)
            require(d==r['shortest'] and h==r['feasible_length'] and 0<d<=h,'distance')
            label='optional'if d<=min(g.fuel,2*g.health)else 'on_path'if d==h else 'detour'
            counts[label]+=1
            seen[t]=dict(geometry=motion.geometry(r),direct=d,feasible=h,label=label,parent=r['parent'])
        require(len(seen)==proof['tasks'],'coverage')
        out[s]=dict(n=len(seen),counts=counts,hard=counts['detour'],matches_previous_count=len(seen)==1865,
            parents=len(set(r['parent']for r in flat)),rows=save(BASE/'goals'/(s+'.json'),seen))
        ids[s]=set(seen)
    require(out['A']==out['B'] and out['archive']['matches_previous_count']and out['archive']['hard']==0,'control')
    save(BASE/'goals/verified.json',dict(registration=tag,out=out,common=len(ids['archive']&ids['A'])))
    print(name(BASE),out,flush=True)
def bank():
    v=read(VALUES/'verified.json');sig=digest(VALUES/'registration.json');proof=v['detail']
    require(v['registration']==sig and proof['support'],'admission')
    key=pin(BASE/'actions',dict(rule='Check both sides and each issued row. No weight update. No inferred gradient.',
                 parent=read(VALUES/'registration.json')['spec']['actor'],registration=sig),
                 [HERE,Path(motion.__file__),X/'lengths112.py',X/'rollout112.py',VALUES/'verified.json',PACKED/'verified.json'])
    table=native_input(motion.curriculum()['family']['native'])
    counts=Counter();histogram=defaultdict(Counter);support=Counter();by=defaultdict(Counter)
    dirs=[VALUES/s for s in 'AB']
    require(all(digest(f/'cases.json')==proof['source'] and digest(f/'train.npz')==proof['data']for f in dirs),'source')
    pool=small_bank('A')['native'];require(small_bank('B')['native']==pool,'native successes')
    record=read(dirs[0]/'cases.json');require(len(table)==960 and set(table)==set(record),'sample')
    with np.load(dirs[0]/'train.npz',allow_pickle=False) as z:data={k:z[k]for k in z.files}
    i=0
    for j,(t,r) in enumerate(sorted(table.items())):
        cases=[]
        for f in dirs:
            p=f/'cases'/(t+'.z');q=p.with_suffix('.json')
            require(digest(q)==record[t]and read(q)==dict(hash=digest(p),task=t,registration=sig),'case identity')
            cases.append(p)
        records=json.loads(zlib.decompress(cases[0].read_bytes()));g=motion.Arena(r);d=g.distance();h=g.least(d)
        require(0<d<=h and r['feasible_length']==h,'reachable')
        skill='optional' if d<=min(g.fuel,2*g.health) else 'on_path' if d==h else 'detour'
        positions=[x['index']for x in records]
        require(positions and positions[0]==0 and positions==sorted(set(positions)),'view order')
        if t not in pool:require(positions==[0]and records[0]['kind']=='unsolved-start','unsolved')
        for x in records:
            p=x['prefix'];a=x['greedy'];b=x['index'];prior=x['old']
            require(len(p)==b and p==pool.get(t,dict(commands=''))['commands'][:b],'prefix')
            require(len(x['rides'])==len(prior)==8 and a==np.argmax(prior),'actions')
            z=course.CourseRide(r)
            for cmd in p:require(not z.step(int(cmd))[1],'premature end')
            grid,geometry,local_=observation(z.view())
            canvas=np.zeros((SIDE,SIDE),dtype=np.uint8);canvas[:grid.shape[0],:grid.shape[1]]=grid
            ret=[]
            for move,ride in enumerate(x['rides']):
                require(ride['commands'].startswith(p+str(move)),'wrong intervention')
                motion.audit(g,ride,(d,h))
                counts.update(rides=1,commands=ride['steps']);ret.append(ride['actual_return'])
            for col,actual in dict(grids=canvas,geometry=geometry,local=local_,old=prior,returns=ret,parent=j,index=b).items():
                require(np.array_equal(data[col][i],np.asarray(actual,dtype=data[col].dtype)),'action bank '+col)
            if 'independent' in x:
                require(x['kind']=='first-difference' and x['independent']['baseline']==x['rides'][a]and
                        x['independent']['changed']==x['rides'][int(pool[t]['commands'][b])],'two paths')
                support['paired']+=1
            delta=dict(points=1,correctable=int(ret[a]==0<max(ret)),greedy_wins=int(ret[a]>0),
                 hopeless_under_greedy_suffix=int(max(ret)==0),all_win=int(min(ret)>0))
            counts.update(delta);histogram[x['kind']].update(delta);by[skill].update(delta);i+=1
    require(all(len(x)==i for x in data.values())and counts==proof['counts'] and support['paired']==proof['paired'] and
            counts['correctable']>=87,'rollout support')
    save(BASE/'actions/verified.json',dict(registration=key,points=counts,by_view=histogram,skills=by,paired=support['paired'],
         limit='Inputs, stored per-action scores, commands, returns and contents. No independent computation of the original logits.'))
    print(name(BASE),dict(by),flush=True)
if __name__=='__main__':
    cpu_only()
    for k in sys.argv[1:]:{'goals':goals,'actions':bank}[k]()
