"""M-55/M-63. New readers of confirmed data; the old reporting entry points remain signed records.
No inference. No changes to retained states, markers or metadata. No unconstrained command-line paths.
"""
from scope112 import *
import cutlist112,confirmedstates112 as new,confirmedcoverage112 as coverage,confirmedchecks112 as localtest
import collections,math
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/trusted-reports'/digest(ENTRY)[:10]
ADDRESS='7e0c436bcbea5ab33afa5b154f781d5ca46cfb1ed163202a8dc3ec7bd67b85fe'
CONFIRMED='b7b8cc21e8905b864cd847937f745f9ce7ee5d6a41667c07f43ef80a552d8922'
CONTROLS={
 'confirmedstates112.py':'a2f2de002a1f3555dc6144ffe5295fe2565102e06cfb0fc73002ceee77e95e21',
 'confirmedchecks112.py':'b72fa9e0acfd3df1857d1976906872f0e7de0d56257fca3d1eba9c38c7941c61',
 'confirmedcoverage112.py':'5dac72955aa801dc71779412cf316c11daa643e67168f25e9b848a2e0df2c455',
 'checks/confirmed-controls/b72fa9e0ac/before.json':'785d74b0e1a41078b1d082c9635935d88c9b624b8befcdd99bd226b014738b5a',
 'checks/confirmed-controls/b72fa9e0ac/verified.json':'ab618773f814a8ff456fc7ee9b3e0c3a7069e710493c5e7d427a827e8afe3126',
 'checks/confirmed-coverage/5dac72955a/faults.json':'2a555e67908b73c0e6d81a2f047aead83efcfa3fe1ca24dafd5c2417520c5d77'
}
def read_ledger():
    require(all(new.file(X/k)==h for k,h in CONTROLS.items())and new.file(coverage.FINAL)==CONFIRMED,'wrong lineage')
    ledger=read(coverage.FINAL)
    require(ledger['inventory']==ADDRESS and read(coverage.SYN)['verified']==CONFIRMED and
            localtest.pins()==read(localtest.BASE/'before.json'),'invalid reference')
    return coverage.enrolled(ADDRESS),ledger['records']
def work(entry):
    # Same quantities as seedbudget.analyze but exclusively from the validated tape and state.
    claim,(m,st,tape,extra),p=entry
    rows=[json.loads(line)for line in tape.splitlines()]
    stats=collections.Counter();lengths=[];worst=(0,'','');calls=0
    for j,g in enumerate(rows,1):
        ride=g['rides']
        require(g['accepted']and len(ride)==len(g['adv'])==4 and g['group']==j and len({t['name']for t in ride})==1,'group')
        require(stats['commands']<1024 and all(t['steps']==len(t['commands'])for t in ride),'first crossing')
        worst=max(worst,max((t['steps'],t['name'],t['status'])for t in ride))
        lengths.append(sum(t['steps']for t in ride));calls+=1
        apply=calls*2 if calls==16 or j==len(rows) else 0
        if apply>0:calls=0
        require(len(g['norms'])==g['applied']==apply and all(math.isfinite(x)and x>=0 for x in g['norms']),'batch')
        stats.update(groups=1,updates=apply,commands=lengths[-1],varying=int(g['varying']),
                nonzero_updates=sum(x!=0 for x in g['norms']),nonzero_advantages=sum(x!=0 for x in g['adv']),
                retries=int(g['kind']=='retry'),wins=sum(t['success']for t in ride),truncated=sum(t['status']=='LIMIT'for t in ride))
        require(g['pending']==4*calls and stats['commands']==g['commands']and stats['updates']==g['updates'],'position')
    require(stats['commands']>=1024 and not calls and
            all(stats[k]==st['counters'][k]==m['end'][k] for k in ('commands','groups','updates')),'actual work')
    return dict(stats,release=claim['files']['receipt.json'],lengths=lengths,longest=list(worst),
                before=stats['commands']-lengths[-1],overshoot=stats['commands']-1024,
                case_pairs=[[g['task'],g['kind']]for g in rows],final=claim['weights'])
def local(root,arm,n):
    entry=new.participant(root,arm,n)
    out=work(entry)
    published=read(root/arm/str(n)/'frozen.json')['steps']['1024']['steps']
    require(all(out[k]==published[k]for k in ('commands','groups','updates','wins','varying','nonzero_advantages','nonzero_updates')),'local metrics')
    return entry[0],out
def component(folder,side,tag,expected):
    entry=new.paired(folder,side,tag,parent=expected['parent'],budget=expected['budget'])
    require(new.sealed.receipt(entry[1][0])==expected['receipt'],'expected receipt')
    return entry
def tandem(folder,tag,expected):
    sig=coverage.match(folder,tag)
    require(sig==expected['receipt'],'registration mismatch')
    left,right=[component(folder,s,tag,expected)for s in ('A','B')]
    (a,b)=(left[1],right[1])
    require(a[0]['identity']==b[0]['identity']and a[0]['end']==b[0]['end'] and
            a[2]==b[2]and a[3]==b[3]and coverage.match(folder,tag)==sig,'unmatched bodies')
    return left,right
def clocks(entry):
    state=entry[1][1]
    obs=coverage.extract('earlyclocks','report',{})(state)
    require(obs['groups']==[list(range(10))] and obs['keys']==list(range(10))and
            set(obs['clock'].values())=={obs['updates']} and obs['updates']==entry[1][0]['end']['updates'],'incomplete clocks')
    return obs
def anchor(pair):
    meta,_,raw,extra=pair[0][1]
    return meta,extra['probe'],json.loads(raw.splitlines()[0])
def traces(known,contents):
    """Check all bytes, including any unexpected neighbors in the synthetic tests."""
    seen=set()
    def descend(p):
        for f in new.canonical(p).iterdir():
            new.canonical(f)
            if f.is_dir():
                require(any(t.is_relative_to(f)for t in contents),'unknown test directory')
                descend(f)
            else:
                require(f in contents and new.file(f)==contents[f],'different test bytes')
                seen.add(f)
    descend(known)
    require(seen==set(contents),'missing test material')
    return {name(p):contents[p]for p in sorted(seen)}
def cases(inv,records):
    samples={}
    def actual(folder,arm,k):
        root=folder/arm/k;gen=D/records[name(root)]['folder']
        require(gen.parent==root and new.snapshot(root)==inv['bindings'][name(root)]['files'],'source')
        return gen
    def record(p,b):
        require(p not in files,'duplicate planned file')
        files[p]=sha(b)
    cases=read(localtest.BASE/'verified.json')['controls']
    for case in localtest.CASES:
        files={}
        source=[actual(new.LOCAL/'archive'/str(n),'independent',new.TAG)for n in (96001,96002)]
        with patch.object(localtest,'put',record):
            root,home,d=localtest.create(case,*source)
        require(new.snapshot(d)==cases[case]['files'],'local test manifest')
        samples.update(traces(root.parent,files))
    for src,targets in (('early',['clean','partial','stale']),('siblings',['clean','partial','stale','body','different'])):
        root=X/src;solo=src=='early'
        a,b=coverage.inp(3)['spec']['names']
        k='S1' if solo else a+'-65536'
        for case in targets:
            files={}
            with patch.object(coverage,'put',record):
                for arm in ('A'if solo else'AB'):
                    path=coverage.copy_fixture(root,arm,k,case,actual(root,arm,k),None if solo else actual(root,arm,b+'-65536'))
            require((path/'registration.json')not in files,'unexpected absent registration')
            files[path/'registration.json']=new.file(root/'registration.json')
            samples.update(traces(path,files))
    return samples
def wanted_failure(fn,reason=None):
    try:v=fn()
    except ValueError as ex:
        require(reason is not None and str(ex)=='need one usable state, got '+str(reason),'wrong refusal: '+str(ex))
        return dict(refused=str(ex))
    require(reason is None,'unconfirmed selection')
    return dict(accepted=sha(pack(v)))
def examples(inv):
    out={};ref=coverage.inp(1)['subjects']['archive']['96001']
    for case in localtest.CASES:
        root=localtest.BASE/case/'local'
        expected=2 if case in ('duplicate','distinct')else 0 if case in ('weights','state')else None
        r=wanted_failure(lambda:local(root,'archive',96001)[1],expected)
        if expected is None:require(r['accepted']==sha(pack(ref)),'local control')
        out['local/'+case]=r
    for case in ('clean','partial','stale'):
        k='S1';folder=coverage.BASE/'copies/early'/case
        claim=inv['bindings'][name(X/'early/A/S1')]['registered']
        r=clocks(component(folder,'A',k,claim))
        require(r==coverage.inp(5)['subjects']['A']['records'][k]['observation'],'component fixture')
        out['single/'+case]=dict(accepted=sha(pack(r)))
    a=coverage.inp(3)['spec']['names'][0];k=a+'-65536'
    claim=inv['bindings'][name(X/'siblings/A'/k)]['registered']
    for case in ('clean','partial','stale','body','different'):
        folder=coverage.BASE/'copies/siblings'/case
        def get():
            m,probe,g=anchor(tandem(folder,k,claim))
            expected=coverage.inp(4)['runs'][a]['old']
            require(probe==expected['first']and m['semantic']==expected['registered']and sha(pack(g['rides']))==expected['group'],'probe')
            return [m['semantic'],probe,sha(pack(g))]
        out['anchor/'+case]=wanted_failure(get,0 if case=='body'else 2 if case=='different'else None)
    return out
def report():
    require(not BASE.exists(),'already issued')
    new.sealed.storage.torch.set_num_threads(1)
    inv,records=read_ledger()
    fixtures=cases(inv,records)
    test=examples(inv)
    rows={};totals=collections.Counter();pairdata={}
    local_results=coverage.inp(1)
    expected_clocks=coverage.inp(5)
    for n,v in sorted(inv['bindings'].items()):
        path=D/n;src=v['source'];arm=v['side'];tag=v['stage']
        if src=='local':
            claim,obs=local(new.LOCAL,arm,tag)
            require(claim==records[n]and obs==local_results['subjects'][arm][str(tag)],'different published local')
            rows[n]=dict(key=claim['key'],metrics=obs)
            totals['local']+=1
        elif arm=='A':
            p=tandem(X/src,tag,v['registered'])
            if src=='siblings':
                m,probe,g=anchor(p)
                z=coverage.inp(4)['runs'][tag.rsplit('-',1)[0]]['old']
                require(m['semantic']==z['registered']and probe==z['first']and sha(pack(g['rides']))==z['group'],'probe')
                totals['anchors']+=1
            pairdata[src+'/'+tag]=dict(key=p[0][0]['key'],tape=sha(p[0][1][2]),extra=p[0][0]['files']['extra.json'])
            for side,item in zip('AB',p,strict=True):
                key=name(X/src/side/tag)
                require(item[0]==records[key]and key not in rows,'unconfirmed paired claim')
                rows[key]=dict(key=item[0]['key'],release=item[0]['files']['receipt.json'])
                if src=='early':
                    actual=clocks(item)
                    require(actual==expected_clocks['subjects'][side]['records'][tag]['observation'],'prior clock reading')
                    totals['clock_slots']+=len(actual['clock'])
                    totals['clock_records']+=1
                    rows[key]['clocks']=actual
                totals['paired']+=1
    require(set(rows)==set(records)and len(pairdata)==92 and totals==dict(local=42,paired=184,anchors=2,clock_slots=800,clock_records=80),'coverage')
    require(fixtures==cases(inv,records)and (inv,records)==read_ledger(),'inputs changed')
    return dict(driver=digest(ENTRY),inputs=CONTROLS,inventory=ADDRESS,prior=CONFIRMED,counts=dict(totals),published=rows,
                paired=pairdata,fixtures=fixtures,controls=test,
                scope='One confirmed generation per reader. Local counts and clocks are delivered directly from its contents. No scoring or optimizer creation.')
if __name__=='__main__':
    require(len(sys.argv)==1,'fixed scope')
    result=report()
    BASE.mkdir(parents=True,exist_ok=False)
    p=BASE/'verified.json';raw=pack(result)
    with p.open('xb')as handle:
        require(handle.write(raw)==len(raw),'short report')
        handle.flush();os.fsync(handle.fileno())
    require(new.file(p)==sha(raw),'output')
    print(name(p),sha(raw),result['counts'],flush=True)
