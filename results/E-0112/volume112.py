"""H-19. Separate changes in trip length on shared tasks from changes in the retry queue."""
from proofsources112 import *
import statistics
TAG='grpo-g4-grpo-s95002-family-fixed-r2'
ROOT=X/'checks/duration'/digest(Path(__file__))[:10]
def stats(data):
    trials=[r for g in data for r in g['rides']]
    n=sorted(r['steps']for r in trials)
    totals=collections.defaultdict(collections.Counter)
    for r in trials:
        totals[r['status']].update(rides=1,steps=r['steps'],bumps=r['bumps'],refuels=r['refuels'],repairs=r['repairs'])
    return dict(groups=len(data),rides=len(n),commands=sum(n),wins=sum(r['success']for r in trials),solved=sum(g['wins']>0 for g in data),
        attempts=sum(bool(g['accepted'])for g in data),spread=sum(bool(g['varying'])for g in data),returns=sum(r['actual_return']for r in trials),
        statuses=totals,bumps=sum(r['bumps']for r in trials),median=statistics.median(n)if n else None,
        p95=n[(len(n)*95-1)//100]if n else None,max=max(n,default=None),tail_commands=sum(t for t in n if t>256))
def pairs(groups):
    left=stats([g for g,v in groups]);right=stats([v for g,v in groups])
    return dict(before=left,after=right,changed_tasks=sum(g['task']!=v['task'] for g,v in groups),
                more_commands=right['commands']-left['commands'],more_bumps=right['bumps']-left['bumps'],
                kept=sum(bool(g['wins'])and bool(v['wins']) for g,v in groups),
                introduced=sum(not g['wins']and bool(v['wins']) for g,v in groups),
                dropped=sum(bool(g['wins'])and not v['wins'] for g,v in groups))
def run():
    path=X/'checks/coverage/8ff4140918'
    proof=read(path/'verified.json');sig,meta,raw,d=tandem(X/'head',TAG+'-720896')
    require(proof['source']==sig and proof['registration']==digest(path/'registration.json'),'source')
    old=oldtape(TAG,read(X/'resolved.json')['registrations'])
    new=list(map(json.loads,raw.splitlines()))
    require(len(new)==4020 and len(old)==4641 and sum(r['steps']for g in new for r in g['rides'])==meta['end']['commands'],'counts')
    common=list(zip(old,new));by_kind=collections.defaultdict(list)
    for g,v in common:
        require(g['kind']==v['kind'] and (g['task']==v['task']or g['kind']=='retry'),'unexpected shift')
        by_kind[g['kind']].append((g,v))
    groups={k:pairs(lst) for k,lst in by_kind.items()}
    uniform=[pair for pair in common if pair[0]['kind']!='retry']
    non_repeat=pairs(uniform)
    total=pairs(common)
    require(sum(v['more_commands']for v in groups.values())==total['more_commands'],'coverage')
    first=proof['actual']['first']
    shared=[common[i-1]for t,i in first.items()]
    require(len(shared)==len(set(first.values())) and all(g['kind']=='native'and g['task']==v['task']for g,v in shared),'same-task group')
    base=pairs(shared);comparison={}
    for l,r in shared:
        comparison[l['task']]=dict(before=stats([l]),after=stats([r]),first=l['group'])
    meta=dict(scope='paired by registered ordinal. Non-retry tasks identical, member ordinal is not a matched stochastic trajectory.',
           seal=digest(path/'verified.json'),code=digest(Path(__file__)),details=save(ROOT/'first.json',comparison),
           all_common=total,aligned_nonretry=non_repeat,native_first=base,by_kind=groups,
           missing_from_new=stats(old[len(new):]))
    save(ROOT/'verified.json',meta)
    print(name(ROOT),{k:(v['after']['groups'],v['more_commands'],v['more_bumps'])for k,v in groups.items()})
    for k in ('all_common','aligned_nonretry','native_first'):
        r=meta[k]
        print(k,[(m['commands'],m['wins'],m['solved'],m['bumps'],m['p95'],m['max'])for m in (r['before'],r['after'])],r['introduced'],r['dropped'])
if __name__=='__main__':run()
