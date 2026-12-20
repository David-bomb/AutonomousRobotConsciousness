from roads112 import *
import struct
def ids(base,add):
    return {t:[base[t]['name'],add[t]['name'],sorted(k for k in base[t].keys()|add[t].keys() if base[t].get(k)!=add[t].get(k))]
            for t in sorted(base.keys()&add.keys())}
def audit(base,add,manifest,routes,input_tapes):
    paired=ids(base,add);counts=defaultdict(Counter)
    changes=defaultdict(set);used=Counter();visits=Counter();observations={};metadata={}
    def replay(src,tid,commands,expected=None):
        a,b=base[tid],add[tid]
        require(identity(a)==identity(b)==tid,'identity')
        x,y=course.CourseRide(a),course.CourseRide(b)
        require(x.shortest==y.shortest,'best')
        for step,action in enumerate(commands):
            v=x.view()
            require(v==y.view(),'input view')
            if v not in observations:
                u=observation(v);w=observation(y.view())
                require(fingerprint(batch([u],'cpu'))==fingerprint(batch([w],'cpu')),'model input')
                observations[v]=True
            lhs=x.step(int(action));rhs=y.step(int(action))
            require(lhs==rhs and lhs[1]==(step+1==len(commands)),'transition')
        r=x.record();s=y.record()
        keys={k for k in r.keys()|s.keys() if r.get(k)!=s.get(k)}
        for k in keys:changes[k].add(tid)
        if keys-{'name'}:
            require(course.short_parent(a['name'])==a.get('parent') and a.get('parent') and
                    course.short_parent(b['name']) is None and r.get('exercise')=='short_navigation' and
                    set(keys)<={'name','stage','group','exercise','geometry'},'unexplained task labels')
            pair={k:[r.get(k),s.get(k)] for k in sorted(keys)}
            require(metadata.setdefault(tid,pair)==pair,'unstable labels')
        fields=('commands','steps','actual_return','status','success','shortest','bumps','refuels','repairs','services','penalty','bonus','length','coverage','stale')
        require(all(r[k]==s[k] for k in fields),'different outcome')
        if expected is not None:
            require(expected['name']==b['name'] and all(expected[k]==s[k] for k in fields),'historical outcomes')
        counts[src].update(commands=len(commands),rides=1,success=s['success'],refuels=s['refuels'],repairs=s['repairs'])
    for parents0 in manifest.values():
        for p in parents0:
            route=routes[p['native']]['route']
            for side in ('prefix','suffix'):
                for j,t in enumerate(p[side]):
                    if t not in paired:continue
                    dist=routes[p['native']]['lengths'][j]
                    seq=route[:dist] if side=='prefix' else route[-dist:]
                    replay('physical-witness',t,''.join(str(k) for k in seq))
                    visits[t]+=1
    require(all(visits[t]==1 for t in paired),'all pairs')
    for a,tape in input_tapes.items():
        for g in tape:
            t=g['task']
            if t not in paired:continue
            for r in g['rides']:
                replay(a,t,r['commands'],r);used[t]+=1
    return dict(pairs=paired,issued=used,counts=counts,fields={k:len(v) for k,v in changes.items()},unique_views=len(observations),metadata=metadata)
def history():
    cpu_only()
    root=X/'checks/duplicates'/digest(Path(__file__))[:10]
    p=F/'endpoint-course';ref=read(p/'tasks.json')
    base=rows_of({**read(F/'train-pools.json'),**read(CASES)})
    add=rows_of(read(p/'train.json'))
    tapes={a:historical_tape(a,c[-1]['budget']) for a,c in program('endpoint').items()}
    pin(root,dict(code=digest(Path(__file__)),rows=len(base),extra=len(add),keys=ids(base,add),cutoffs={a:c[-1]['budget'] for a,c in program('endpoint').items()}),
        [F/'train-pools.json',CASES,p/'train.json',p/'tasks.json',p/'witness.json',F/'protocol.py',e(101)/'course.py',X/'resolved.json'])
    report=audit(base,add,ref['parents'],read(p/'witness.json'),tapes)
    save(root/'comparison.json',report)
    require(len(report['metadata'])==6 and set(report['fields'])=={'name','stage','group','exercise','geometry'},'unexpected fields')
    receipt0=dict(hash=digest(root/'comparison.json'),n=len(report['pairs']),used=len(report['issued']),
              counts=report['counts'],fields=report['fields'],unique_views=report['unique_views'])
    save(root/'verified.json',receipt0)
    print(receipt0,flush=True)
if __name__=='__main__':history()
