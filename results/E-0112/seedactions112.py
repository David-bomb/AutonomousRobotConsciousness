"""M-46. Use the existing M-04 dev protocol. Lock all states first and avoid any duplicate of prior published subjects."""
from scope112 import *
import cutlist112
import seedgroups112 as g
import collections,statistics
from functools import lru_cache
ENTRY=Path(__file__);BASE=X/'checks/dispersion-order-dev'/digest(ENTRY)[:10]
S=g.S;ledger=g.ledger;safe=g.sg.safe
def prior():
    table=read(ledger.INDEX);cache={};start={}
    def track(v):
        source=D/v['file'];w=v['weights']
        require(source.is_file()and v['tape']==digest(source),'prior tape')
        if w in cache:require(read(D/cache[w]['file'])==read(source),'reuse disagreement')
        cache[w]=v
    for stage in ('E50','M1'):
        entry=table['stages'][stage];doc=read(D/entry['source'])
        require(digest(D/entry['source'])==entry['seal'],'parent dev')
        for arm,key in zip(g.ARMS,('historical','current')):
            v=doc[key]
            item=dict(file=v['source'],tape=v['tape'],weights=v.get('tensors',v['weights']))
            track(item)
            if stage=='E50':start[arm]=item
    data=read(g.PRIOR)['subjects']
    for arm in g.ARMS:
        for seed in g.SEEDS:
            z=data[arm][str(seed)]['scores'];q=z['M1']
            require(z['E50']['weights']==start[arm]['weights'] and z['E50']['tape']==start[arm]['tape'],'E50')
            track({k:q[k]for k in ('file','tape','weights')})
    return cache,start
def settings():
    spec,reg=g.validate();catalog,start=prior()
    require(all(v['weights']==spec['actor'][k]['weights']for k,v in start.items()),'weights')
    return dict(order=reg,script=digest(ENTRY),cohort=digest(g.PRIOR),parent=g.sg.master(),
        skills=digest(ledger.INDEX),policy=sha(pack(catalog)),initial=start,driver=digest(safe.ENTRY),lock=digest(g.lock.ENTRY),
        visits='First frozen measurement or a verified existing tape. All 20 seeds, both parents. No reranking.')
def register():
    S.early.setup();spec=settings()
    require(not (g.BASE/'frozen.json').exists(),'too late')
    print(name(BASE),save(BASE/'registration.json',spec),flush=True)
def ready():
    require(settings()==read(BASE/'registration.json'),'panel setup')
    frozen=read(g.BASE/'frozen.json')
    require(frozen['master']==digest(g.BASE/'registration.json')and
            set(frozen['proof'])=={a+'/'+str(n)for a in g.ARMS for n in g.SEEDS} and
            frozen['control']==digest(g.place('rebuilt',95002)/'frozen.json'),'frozen controls')
    guard=dict(reg=digest(BASE/'registration.json'),generation=digest(g.BASE/'frozen.json'))
    return frozen,guard
def measure():
    S.early.setup();snap,owner=ready();known,_=prior();calls={};issued={}
    arena=S.dev.panel();seals=g.sg.panel()
    dispatch=safe.make(owner,BASE)
    with g.lock.install(safe,calls):
        for seed in g.SEEDS:
            for arm in g.ARMS:
                item,res=g.endpoint(arm,seed,snap);dest=BASE/arm/str(seed);net=res[1]['net']
                h=res[0]['weights'];key=arm+'/'+str(seed)
                require(h==g.J.initial_weights(net) and item['proof']['weights']==h,'actor')
                receipt=None
                if h in known:
                    source=known[h];file=D/source['file']
                    require(source['tape']==digest(file) and not (dest/'dev-start.json').exists(),'changed or duplicate prior')
                else:
                    before=g.order.learn.fingerprint(res[1])
                    score=dispatch(S.terminal.act.cuda_policy(net),dest)
                    require(before==g.order.learn.fingerprint(res[1]) and score['weights']==h,'changed by assessment')
                    require(safe.verify(dest,safe.key(dest,owner,h,seals))==score,'result')
                    file=dest/'dev.json';receipt=digest(dest/'dev-published.json')
                    known[h]=dict(file=name(file),tape=score['tape'],weights=h)
                data=S.scan(arena,file,h)
                issued[key]=save(dest/'observed.json',dict(owner=owner,point=snap['proof'][key],marker=receipt,score=data))
                print(key,data['wins'],'new' if receipt else 'reuse',flush=True)
    require(owner==ready()[1],'mutation')
    proof={name(D/r):digest(D/r) for r in calls}
    require(calls==proof,'marker change')
    print(name(BASE),save(BASE/'issued.json',dict(owner=owner,observed=issued,claims=calls)),len(calls))
def summary():
    S.early.setup();snap,owner=ready();old,parents=prior();skills=read(ledger.INDEX)['skills'];arena=S.dev.panel()
    layout=read(g.PRIOR)['subjects'];session=read(BASE/'issued.json');seals=g.sg.panel()
    require(owner==session['owner'] and session['observed'].keys()==snap['proof'].keys(),'issued')
    def trips(v):
        data=ledger.load(D/v['file'],v['tape'])
        require(len(data)==100 and set(q['name']for q in data)==skills.keys(),'maps')
        return {q['name']:q for q in data}
    reports={};pairs={};summary={};by_map={};pending=set();clocks=set();duplicates=0
    for arm in g.ARMS:
        reports[arm]={};starts=trips(parents[arm]);initial=ledger.report(starts,skills)
        rows=[];best=[];work=collections.Counter()
        for seed in g.SEEDS:
            key=arm+'/'+str(seed);dest=BASE/arm/str(seed);f=dest/'observed.json';b=read(f);sample=b['score'];h=sample['weights']
            require(b['owner']==owner and digest(f)==session['observed'][key]and b['point']==snap['proof'][key],'obs')
            record,z=g.endpoint(arm,seed,snap)
            require(h==z[0]['weights'] and S.scan(arena,D/sample['file'],h)==sample,'replay')
            clocks.add(record['clock']['order'])
            if b['marker']:
                require(safe.verify(dest,safe.key(dest,owner,h,seals))['tape']==sample['tape'] and
                        digest(dest/'dev-published.json')==b['marker'] and h not in old,'duplicate')
                pending.add(name(dest/'dev-start.json'))
            else:
                require(h in old or h in [x['weights']for x in by_map.values()],'unknown prior')
                duplicates+=1
            by_map[key]=dict(weights=h,file=sample['file'],tape=sample['tape'])
            free=layout[arm][str(seed)]['scores']['M1'];r=trips(free);m=ledger.mapset(sample,skills)
            actual=dict(**ledger.report(m,skills),**ledger.identify(sample));rows.append(actual)
            top=initial if initial['n']>=actual['n'] else actual
            best.append(top)
            changed=ledger.pair(r,m,skills);preserved=ledger.pair(starts,m,skills)
            work.update(dict(commands=record['end']['commands'],replaced=len(record['overrides']),updates=record['end']['updates'],
                groups=record['end']['groups'],positive=record['signal']['nonzero'],equal_routes=changed['identical'],
                nonzero_adv=record['clock']['advantages'],gained=len(changed['gained']),lost=len(changed['lost'])))
            reports[arm][str(seed)]=dict(result=actual,parent=parents[arm],vs_unrestricted=changed,vs_E50=preserved,
                best='E50'if top is initial else'M1',gap=top['n']-actual['n'],cost=record['end'],common_prefix=record['common'])
        summary[arm]=dict(terminal=ledger.cross(rows,skills),maximum=ledger.cross(best,skills),work=work,
            mean_gap=statistics.mean(v['gap'] for v in reports[arm].values()))
    for seed in g.SEEDS:
        u,v=[trips(by_map[arm+'/'+str(seed)]) for arm in g.ARMS]
        pairs[str(seed)]=ledger.pair(u,v,skills)
    require(len(clocks)==1 and len(pending)+duplicates==40 and
         session['claims']=={k:digest(D/k) for k in pending},'incomplete calls')
    result=dict(owner=owner,issued=digest(BASE/'issued.json'),active=len(pending),reused=duplicates,order=next(iter(clocks)),
            results=reports,cross=pairs,summary=summary,control=snap['control'],scope='Last GRPO stage on a fixed schedule only.')
    print(name(BASE),save(BASE/'verified.json',result),summary,flush=True)
if __name__=='__main__':{'register':register,'measure':measure,'verify':summary}[sys.argv[1]]()
