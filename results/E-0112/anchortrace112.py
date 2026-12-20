"""H-31. Count physical native proposals and test replacement of two training streams only."""
from scope112 import *
import cutlist112 as limits
import anchorcontrol112 as program,anchorcopy112 as source
import refresh112 as stock,reissue112 as taps
import collections
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/anchor-impact'/digest(ENTRY)[:10]
INDEX=X/'checks/issued-census'/digest(X/'census112.py')[:10]
TAGS=read(program.DEST/'registration.json')['spec']['order']
def rules():
    require(len(TAGS)==2,'scope')
    limits.limits()
    reg=read(program.DEST/'registration.json')
    require(all(digest(D/k)==v for k,v in reg['source'].items()),'source')
    return reg
def key_of(x):return x['steps'],x['commands']
def proposals(home,k,n):
    tag=k+'-'+str(n)
    proof,meta,raw=taps.paired_read(home,tag)
    require(meta['identity']['budget']==n and meta['identity']['config']['course']==k.split('95002-')[1],'supplier')
    cutoff=read(home/'verified.json')
    require(cutoff['registration']==meta['identity']['registration'] and
        any(x['key']==proof['key'] for x in cutoff['outputs'][k]),'receipt')
    return proof['key'],raw
def bank(home,env,methods):
    best={};filled={};total={}
    for k in methods:
        src,tape=proposals(home,k,262144);count=collections.Counter();hist=collections.defaultdict(list)
        for g in map(json.loads,tape.splitlines()):
            t=g['task']
            if t not in env:continue
            count.update(groups=1,rides=len(g['rides']),wins=g['wins'])
            for j,r in enumerate(g['rides']):
                if not r['success']:continue
                exact=stock.verify_physical(env[t],r);loc=[k,g['group'],j]
                hist[t].append(dict(locator=loc,route=sha(exact['commands'].encode()),steps=exact['steps']))
                if t not in best or key_of(exact)<key_of(best[t]['record']):best[t]=dict(record=exact,locator=loc)
        filled[k]=dict(checkpoint=src,actual=count,by_id=hist)
        total[k]=dict(wins=count['wins'],maps=len(hist),unique=sum(len({v['route']for v in z})for z in hist.values()))
    return dict(by_method=filled,best=best,summary=total)
def prior():
    stock.cpu_only()
    a,env,root,sizes=stock.prior_maps('A')
    b,env2,root2,other=stock.prior_maps('B')
    require(env==env2 and a==b and sizes==other,'two native bases')
    return a,env
def bound():
    """A strictly better candidate cannot be displaced by a worse one in any larger inventory."""
    rules()
    base,env=prior()
    marked=bank(stock.SIB,env,TAGS);look=marked['best']
    scores={t:dict(record=r,locator='earlier bank')for t,r in base.items()if t in look}
    signed=read(INDEX/'scope.json')['candidates']
    valid=read(BASE/'bound-design.json')['candidates']
    for k in valid:
        ledger=read(INDEX/'branches'/(k+'.json'))
        n=limits.limits()[k]
        info=ledger['cuts'][str(n)]
        mark,m,raw=taps.paired_read(X/signed[k]['folder'],info['source'])
        require(mark['key']==info['key'] and sha(raw)==info['raw'],'prefix')
        for g in map(json.loads,raw.splitlines()):
            t=g['task']
            if t not in look:continue
            for j,r in enumerate(g['rides']):
                if not r['success']:continue
                if t not in scores or key_of(r)<key_of(scores[t]['record']):
                    scores[t]=dict(record=stock.verify_physical(env[t],r),locator=[k,g['group'],j])
    relation={}
    for t,v in look.items():
        cmp='absent'
        if t in scores:
            before,after=key_of(scores[t]['record']),key_of(v['record'])
            cmp='strictly_better_elsewhere' if before<after else 'same_route' if before==after else 'possibly_used'
        relation[t]=cmp
    table=collections.Counter(relation.values())
    output=dict(coverage=len(valid),record=marked,known=scores,verdict=relation,summary=table,
        proof=digest(BASE/'bound-design.json'),scope='Only original native source proposals. A strict bound uses no unsealed suppliers; equal routes can change provenance.')
    save(BASE/'bound.json',output)
    print(name(BASE),len(valid),marked['summary'],table)
def register():
    rules()
    keys=sorted(k for k in limits.limits()if k not in TAGS and (INDEX/'branches'/(k+'.json')).is_file())
    save(BASE/'bound-design.json',dict(candidates=keys,basis=digest(INDEX/'scope.json'),scope=digest(limits.LIMITS),script=digest(ENTRY),
        old=digest(stock.SIB/'verified.json'),contrast=digest(program.DEST/'registration.json')))
    print(name(BASE),len(keys))
def paired():
    """Reconstruct the first bank from its two inputs in isolation. No later policy or external summary."""
    rules();stock.cpu_only()
    spec=read(stock.REFRESH/'registration.json')['spec']['sources']
    require(set(spec)==set(limits.limits()) and all(spec[k]['budget']==262144 for k in TAGS),'release sizes')
    keys=read(program.DEST/'verified.json');require(keys['registration']==digest(program.DEST/'registration.json'),'corrected')
    _,env=prior();owners=bank(program.DEST,env,TAGS)
    reports=[]
    for arm in 'AB':
        original=stock.bundle(stock.REFRESH,arm)[0]
        updated=dict(spec)
        for k in TAGS:
            stage=stock.verified_transfer(program.DEST,k,262144)
            updated[k]=dict(spec[k],root=name(program.DEST),receipt=stock.pair_input(stage))
        now,counts=stock.refresh(updated,arm)
        old=original['best'];new=now['best']
        require(all(original['prefixes'][k]==now['prefixes'][k] for k in spec if k not in TAGS),'other streams')
        marks=lambda x:{k:v for k,v in x.items()if v['source']=='online' and v['locator'][0]in TAGS}
        delta=dict(gained=sorted(new.keys()-old.keys()),lost=sorted(old.keys()-new.keys()),
            route=sorted(t for t in old.keys()&new.keys()if key_of(old[t]['record'])!=key_of(new[t]['record'])),
            identity_only=sorted(t for t in old.keys()&new.keys()if old[t]!=new[t]and old[t]['record']==new[t]['record']))
        involved=set().union(*map(set,delta.values()))
        require(involved<=marks(old).keys()|marks(new).keys(),'other input changed')
        report=dict(old=sha(pack(old)),new=sha(pack(new)),counts=counts,delta=delta,original=marks(old),corrected=marks(new),
                    cases={t:[old.get(t),new.get(t)]for t in involved})
        reports.append(report)
    require(reports[0]==reports[1],'unmatched selection')
    save(BASE/'verified.json',dict(program=digest(ENTRY),evidence=digest(BASE/'bound.json'),sources=digest(program.DEST/'verified.json'),
         bank=digest(stock.REFRESH/'verified.json'),proposal=owners,comparison=reports[0]))
    print(name(BASE),owners['summary'],len(reports[0]['original']),len(reports[0]['corrected']),reports[0]['delta'])
if __name__=='__main__':{'register':register,'bound':bound,'paired':paired}[sys.argv[1]]()
