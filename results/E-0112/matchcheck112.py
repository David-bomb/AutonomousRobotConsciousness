"""H-09/10/18: check published training commands against the unwrapped selection classes.
No pilot panel is accessed. Compare the two equal schedules on their live, complete read boundaries.
"""
from matched112 import *
import matchedpair112 as twins,walkproof112 as motion
import collections
WHERE=X/'checks/issued-matched'/digest(Path(__file__))[:10]
def distances(components):
    result={};dedup={};stats=Counter()
    for data in components.values():
        for group in data.values():
            for r in group:
                key=motion.geometry(r)
                if key not in dedup:
                    arena=motion.Arena(r)
                    d=arena.distance();n=arena.least(d)
                    dedup[key]=(d,n)
                d,n=dedup[key]
                require(result.setdefault(r['task_id'],(key,d,n))==(key,d,n),'alias conflict')
                require((d,n)==(r['shortest'],r['feasible_length']),'distance '+r['name'])
                stats.update(rows=1,detour=d!=n)
    return result,dict(stats,physical=len(dedup),distinct=len(result))
def actors(kind):
    if kind!='long':return []
    names=read(twins.ROOTPAIR/'historical.json')['order']
    reg=read(twins.ROOTPAIR/'registration.json')
    require(read(twins.ROOTPAIR/'verified.json')['registration']==digest(twins.ROOTPAIR/'registration.json'),'earlier control')
    require(set(names)<=set(schedules(kind))and len(names)==2,'pair names')
    def key(a):return [{k:v for k,v in c.items()if k!='course'}for c in schedules(kind)[a]]
    require(key(names[0])==key(names[1]) and all(r['far_per_six']==0 for r in key(names[0])),'changed rate')
    require(reg['spec']['order']==names,'order')
    return names
def start(kind,extra,maps,cfg):
    ordinary,p=make_queue(kind,extra,maps,cfg,False)
    compact,_=make_queue(kind,extra,maps,cfg,True)
    restarts={}
    if kind in ('service','detour'):
        keys=[k for k in compact.rng if k.startswith('aux-')]
        require(len(keys)==3 and {k[4:]for k in keys}==set(ordinary.draw_rng),'nested draws')
    return ordinary,compact,p,restarts
def roundtrip(kind,add,maps,c,compact,history):
    st=tensor_tree(qstate(compact))
    missing=next((k for k in st['rng']if k.startswith('aux-')),next(iter(st['rng'])))
    test=copy.deepcopy(st);del test['rng'][missing]
    other,_=make_queue(kind,add,maps,c,True)
    before=fingerprint(qstate(other))
    try:reload_queue(other,test)
    except ValueError:pass
    else:raise ValueError('missing rng accepted')
    require(fingerprint(qstate(other))==before,'mutated on rejection')
    reload_queue(other,st)
    history[str(compact.i)]=dict(omitted=missing,expected=fingerprint(st),pending=len(getattr(compact,'batch',[])))
    return other
def program(kind,a,series,maps,add,depth,plan):
    ordinary,compact,pools,restore=start(kind,add,maps,series[0])
    rows=rows_of(pools);source=sha(pack(rows))
    book=collections.OrderedDict();result={};total=0;prior=b'';parent=None
    for c in series:
        ordinary.begin_block(c);compact.begin_block(c)
        n=c['budget'];tag0=tag(a,n)
        args=[fetch(MATCH/kind,s,tag0,'groups',n) for s in 'AB']
        m,st,tape,stats=args[0];b,other,lines,alt=args[1]
        require(receipt(m)==receipt(b)and tape==lines and stats==alt and fingerprint(st)==fingerprint(other),'arms')
        t=m['identity']
        if parent is None:
            parent='RANDOM-'+str(c['seed']) if c['origin']=='scratch' else plan['origin']['key']
        expected={k:v for k,v in c.items()if k not in ('source_weights','family_bank',TOKENS[kind])}
        require(pack(t['config'])==pack(expected)and t['tasks']==source and t['parent']==parent,'binding')
        require(tape.startswith(prior)and t['prefix']==sha(prior)and t['options']['bank']==plan['material']['raw'],'bank or prefix')
        count=Counter();fresh=0;groups=0;begin=total;pool=Counter()
        for line in tape[len(prior):].splitlines():
            log=json.loads(line);tid=log['task']
            require(total<n and log['group']==ordinary.i+1 and log['accepted'] and len(log['rides'])==4,'order or budget')
            check_issue(ordinary,log,c,kind);check_issue(compact,log,c,kind)
            if compact.i in (13,155):compact=roundtrip(kind,add,maps,series[0],compact,restore)
            require(ordinary.i==compact.i==log['group'],'index')
            if tid not in book:
                if len(book)>=48:book.popitem(last=False)
                book[tid]=motion.Arena(rows[tid])
            geom,d,h=depth[tid];require(geom==motion.geometry(rows[tid]),'map')
            for r in log['rides']:count.update(motion.audit(book[tid],r,(d,h)))
            groups+=1;fresh+=1
            total=begin+count['steps'];pool[log['kind']]+=1
            stop=fresh==16 or total>=n
            need=2*fresh if stop else 0
            require(log['commands']==total and log['applied']==need==len(log['norms']),'batch')
            if stop:fresh=0
            require(log['pending']==4*fresh,'pending')
        require(total>=n and not fresh and compact.i==m['end']['groups'] and m['end']['commands']==total
                and m['end']['updates']==2*compact.i,'counters')
        require(fingerprint(tensor_tree(qstate(compact)))==fingerprint(st['queue']),'issued queue')
        require(ordinary.weak==compact.weak and ordinary.i==compact.i,'native sampler')
        if kind!='long':
            require(all(v.getstate()==compact.rng['aux-'+k].getstate()for k,v in ordinary.draw_rng.items()),'inner generator')
        result[str(n)]=dict(actual=m['end'],parts=m['parts'],weights=m['weights'],tape=sha(tape),stats=m['extra'],
            commands=count,pools=pool,groups=groups,inputs=t['tasks'],first=t['before'])
        print(kind,a,n,total,compact.i,flush=True)
        parent=m['semantic'];prior=tape
    return dict(boundaries=result,restarts=restore)
def trial(kind):
    cpu_only();root=MATCH/kind;out=WHERE/kind
    active=read(root/'registration.json')['spec']
    require(digest(root/'registration.json')==read(root/'verified.json')['registration'],'registration')
    require(pack(active['schedules'])==pack(schedules(kind))and active['mixtures']==screening(kind),'historical settings')
    whole=[];extra=[];actor=actors(kind)
    for s in 'AB':
        maps,status=bundle(LAYOUT,s);data,proof=bundle(MATCH/(kind+'-bank'),s)
        require(proof==active['material']and status['raw']==active['layout']and proof['detail']['training_support'],'registered data')
        whole.append(maps);extra.append(data)
    require(whole[0]==whole[1] and extra[0]==extra[1],'maps')
    key=pin(out,dict(stage=kind,twins=actor,settings=active['mixtures'],fixed_schedule=True,
            maps=active['layout'],additional=active['material']['raw']),
            [Path(__file__),Path(motion.__file__),X/'lengths112.py',*C_MATCH,root/'registration.json',root/'verified.json'])
    maps=whole[0];add=extra[0]
    dist,amount=distances({'base':maps['base'],'family':maps['family'],'addition':add['rows']})
    data={a:program(kind,a,series,maps,add,dist,active)for a,series in schedules(kind).items()}
    if actor:require(data[actor[0]]==data[actor[1]],'twin difference')
    save(out/'verified.json',dict(registration=key,counts=amount,replays=data,equal_on_all=actor,
       limits='Training only. Does not reproduce external pilot selection. The two identical schedules are not independent seeds.'))
    print(name(out),amount,actor)
def archive(kind):
    cpu_only();p=X/'checks/matched'/kind/(digest(X/'matched112.py')[:10]+('-archive' if kind=='detour'else'-own'))
    require(digest(p/'bank.z')==read(p/'report.json')['bank']and digest(p/'report.json')==read(p/'verified.json')['report'],'bank')
    data=json.loads(zlib.decompress((p/'bank.z').read_bytes()))
    maps=dict(base=read(F/'train-pools.json'),family=read(CASES))
    a=actors(kind);d,c=distances({'data':data['rows']})
    for name_,seq in schedules(kind).items():
        normal,q,_,restore=start(kind,data,maps,seq[0])
        normal.begin_block(seq[0]);q.begin_block(seq[0])
        rows=historical_tape(name_,seq[-1]['budget'])
        for idx in range(1,157):
            r=next(rows)
            check_issue(normal,r,seq[0],kind);check_issue(q,r,seq[0],kind)
            if idx in (13,155):q=roundtrip(kind,data,maps,seq[0],q,restore)
            if r['commands']>=seq[0]['budget']:break
        require(restore,'no restore')
    print(kind,c,len(a))
if __name__=='__main__':
    for x in sys.argv[2:]:{'archive':archive,'live':trial}[sys.argv[1]](x)
