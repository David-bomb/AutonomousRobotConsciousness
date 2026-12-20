"""M-27. Compare identical group positions and distinguish policy-only rides from prefixes, without fitting."""
from scope112 import *
import cutlist112
import collections
ENTRY=Path(__file__);ROOT=X/'checks/prefix-pairs'/digest(ENTRY)[:10]
SRC=X/'checks/supply-issue'/digest(X/'supplyproof112.py')[:10]
def stats(pairs):
    counts=collections.Counter()
    for x,y in pairs:
        require(x[0]==y[0] and x[1]==0 and 4*y[1]<y[2],'identical assignment')
        counts.update(groups=1,rides=4,base_success=x[3],new_success=y[3],same=x[3]==y[3],gained=x[3]<y[3],lost=x[3]>y[3],
             base_steps=x[2],steps=y[2],forced=4*y[1],choices=y[2]-4*y[1])
    counts.update(maps=len({x[0]for x,y in pairs}))
    return dict(counts)
def run(key):
    folder=SRC/key/'suffix'
    proof=read(folder/'verified.json')
    require(proof['check']==digest(X/'supplyproof112.py') and proof['detail']['ordered']==digest(folder/'groups.json'),'binding')
    d=read(folder/'groups.json')
    regular,reverse=sorted(d)
    require(regular.endswith('no-prefix') and reverse.endswith('reverse-prefix'),'order')
    a,b=d[regular],d[reverse]
    n=min(len(a),len(b));pairs=list(zip(a[:n],b[:n],strict=True))
    require(n>0 and all(x[0]==y[0] for x,y in pairs),'assignment')
    cuts={}
    for budget,value in proof['detail']['equal_groups'].items():
        m=value['matched'];prefix=pairs[:m]
        none=[z for z in prefix if z[1][1]==0]
        used=[z for z in prefix if z[1][1]>0]
        total=stats(prefix)
        require(total['base_success']==value['plain']['wins'] and total['new_success']==value['reverse']['wins'] and
                total['forced']==value['reverse']['forced'] and total['steps']==value['reverse']['steps'] and total['base_steps']==value['plain']['steps'],'reduction')
        sub=dict(full_exposure=stats(none),warmed=stats(used))
        require(all(sum(q[field]for q in sub.values())==total[field]for field in ('groups','rides','base_success','new_success','forced','choices')),'credit')
        cuts[budget]=dict(total=total,updates=[a[m-1][4],b[m-1][4]],buckets=sub,
                categories={k:stats([z for z in prefix if z[1][5]==k])for k in sorted({z[1][5]for z in prefix})})
    last=cuts[str(max(map(int,cuts)))]
    require(last['total']['groups']==n and last['buckets']['warmed']['new_success']==proof['totals']['won_with_prefix'],'all helped')
    summary=dict(code=digest(ENTRY),report=digest(folder/'verified.json'),totals=[dict(calls=len(z),maps=len(set(t[0]for t in z)))for z in (a,b)],
                 cuts=cuts,meaning='one position is four sampled rides, action samples do not form deterministic pairs. Overlapping map IDs across buckets. Descriptive only.')
    save(ROOT/(key+'.json'),summary)
    print(name(ROOT),key,summary['totals'],last['buckets'])
if __name__=='__main__':
    for k in ('archive','actual'):run(k)
