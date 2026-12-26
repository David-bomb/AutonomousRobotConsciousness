"""Training-only audit of the supplementary inputs, apart from the 161 GRPO tapes."""
from refresh112 import *
INVENTORY=X/'inventory'
LATE_STOCK=F/'service-cut-native-bank/result.json'
AUXILIARY=('second-observed-reversal/result.json','observed-eight-actions/result.json','achieved-prefix-native/result.json')
E9_ROOT=e(109)
def stock_proof():return X/'checks'/('supplement-'+digest(Path(__file__))[:10]+'.json')
def legacy_source_ids():
    base=E9_ROOT/'support-v1'
    require(digest(base/'manifest.json')==read(base/'seal.json')['manifest'],'support')
    return read(base/'manifest.json')
def mission_files():
    inputs=legacy_source_ids()['files']
    def guarded(f):
        require(digest(f)==inputs[name(f)],'support '+name(f))
        return read(f)
    for k in AUXILIARY:
        f=F/k
        for t,v in guarded(f)['best'].items():yield t,None,v.get('record',v),k,t
    for t,h in guarded(F/'achieved-prefix-release/result.json')['files'].items():
        f=F/'achieved-prefix-release/cases'/(t+'.json');require(digest(f)==h,'release')
        for i,r in guarded(f)['native_records'].items():yield t,None,r,'release',[t,i]
    for x in guarded(F/'service-specialists/result.json')['summaries']:
        location=F/'service-specialists'/x/'train'
        for f in sorted(location.glob('*.json')):
            for r in guarded(f):yield None,r['name'],r,'greedy-'+x,f.relative_to(F).as_posix()
    for f in sorted(D/k for k in inputs if '/service-source-transfer/candidates/' in k and Path(k).parent.name in ('fit','selection')):
        for r in guarded(f):yield None,r['name'],r,'mixture',f.relative_to(F).as_posix()
def extra_legacy():
    d=read(F/'remaining-native-rollouts/result.json')
    top={t:dict(record=q['record'],source='add22',locator=[q['actor'],q['replicate']]) for t,q in d['new'].items()}
    require(len(top)==22,'remaining')
    rev=F/'reverse-unreached-exploration'
    cert=read(rev/'result.json')['cases']
    for tid in read(F/'reverse-native-expansion/data.json')['selected']:
        f=rev/'cases'/(tid+'.json')
        require(cert[tid]==digest(f) and tid not in top,'reverse')
        a=read(f)
        fr=[q for q in a['forward'] if q['success']]
        back=[q['native'] for q in a['inverse'] if q['native'] and q['native']['success']]
        top[tid]=dict(record=min(fr or back,key=lambda q:(q['steps'],q['commands'])),source='add46')
    require(len(top)==68,'22+46')
    return top
def boundaries2():
    j=read(X/'resolved.json')['registrations']
    early=boundaries()
    full={k:v['cutoff'] for k,v in j.items()}
    plus={a:b for a,b in full.items() if b!=early.get(a)}
    require(len(plus)==28 and set(early)&set(plus)=={R34} and plus[R34]==524288,'increment')
    return plus
def trace(best):
    return {t:(b['record']['steps'],b['record']['commands']) for t,b in best.items()}
def compare_stock(A0,B0):
    return dict(new=sorted(B0.keys()-A0.keys()),gone=sorted(A0.keys()-B0.keys()),
        changed=sorted(k for k in A0.keys()&B0.keys() if A0[k]!=B0[k]))
def combine(spec,arm,env,stock,extras,additions,expected=None):
    before=set(stock['best']);rev={v['name']:t for t,v in env.items()}
    require(len(rev)==960,'native names')
    best={t:dict(record=v['record'],source='original680') for t,v in stock['best'].items()}
    counts=defaultdict(Counter)
    delta=consume(spec,arm,best,env,counts,expected,stock['prefixes'])
    heads={**stock['prefixes'],**delta}
    require(len(heads)==161,'all sources')
    snapped=trace(best)
    upstream={};auxiliary={}
    for t,n,r,source,locator in extras:
        if t is None:t=rev[n]
        if source not in auxiliary:auxiliary[source]=set()
        old=best.get(t)
        intake(best,env,counts,t,r,source,locator)
        if best.get(t) is not old:
            auxiliary[source].add(t)
            upstream.setdefault(t,[]).append(source)
    early_winners={}
    for t,v in best.items():
        v['record']=verify_physical(env[t],v['record'])
        early_winners[t]=v if v['source']!='original680' else stock['best'][t]
    alt=trace(best)
    completed=early_winners.copy()
    for t,v in additions.items():
        verify_physical(env[t],v['record'])
        completed.setdefault(t,v)
    info=dict(first=len(before),after_online=len(snapped),after_panels=len(best),full=len(completed),
        proposals={s:len(t) for s,t in auxiliary.items()},members=Counter(v['source'] for v in completed.values()),
        consumed=counts,aux_diff=compare_stock(snapped,alt),remaining=compare_stock(alt,trace(completed)),
        delta=compare_stock(snapped,trace(completed)))
    return dict(prefixes=heads,best=completed,upstream=upstream),best,info
def measure():
    cpu_only();plus=boundaries2()
    reference=legacy_source_ids()['cut']
    first=read(FIRST_STOCK)
    require(digest(FIRST_STOCK)==read(inventory_proof())['original'],'control 680')
    expected={a:{k:p[k] for k in ('commands','groups','prefix')} for a,p in reference.items()}
    spec=points(plus,True);env=native_input(read(CASES)['native'])
    result,after,info=combine(spec,'hist',env,first,mission_files(),extra_legacy(),expected)
    target=read(LATE_STOCK)
    require(result['prefixes']==expected and target['prefixes']=={a:v['prefix'] for a,v in expected.items()},'prefix census')
    for s,v in info['consumed'].items():
        require(dict(checked=v['trips'],won=v['wins'],commands=v['commands'])==target['sources'][s],s)
    require(after==target['best'] and len(after)==703,'703')
    old=E9_ROOT/'native/hist'
    check0=read(old/'result.json')
    require(digest(old/'pool.json')==check0['pool'],'legacy')
    require(result['best']==read(old/'pool.json')['best'] and len(result['best'])==771,'771')
    student=X/'checks/students/S38'/(digest(X/'apprentice112.py')[:10]+'.json')
    parents=read(student)['parents']
    def subset(keys):
        x={t:parents[t] for t in sorted(parents.keys()&set(keys))}
        return dict(maps=len(x),draws=sum(x.values()),parents=x)
    changed=info['delta']
    data={'from_16':subset(check0['links']),'new':subset(changed['new']),'changed':subset(changed['changed'])}
    require(data['from_16']['maps']==24 and data['from_16']['draws']==16717 and len(set(check0['links'][k] for k in data['from_16']['parents']))==16,'attribution')
    for k,x in data.items():print(k,x['maps'],x['draws'])
    print('outside',info['after_online'],info['after_panels'],info['full'],info['members'])
    print(name(stock_proof()))
    save(stock_proof(),dict(original_680=digest(FIRST_STOCK),original_703=digest(LATE_STOCK),original_771=check0['pool'],
        physical=sha(pack(result['best'])),info=info,student=digest(student),draws=data,plan=plus))
if __name__=='__main__':measure()
