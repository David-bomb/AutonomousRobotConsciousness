"""Rebuild from released training rows; never call the legacy stage loaders."""
from engine112 import *
import group_curriculum as curriculum
from families import service_example
import open_stage
sys.path.insert(0,str(e(18)/'audit'))
from audit_splits import shape
def raw_inputs():
    return [e(96)/'train.jsonl',e(99)/'train.json',e(100)/'training-bank.json',e(95)/'data/train.jsonl',e(95)/'data/manifest.json',e(93)/'data/train.jsonl',e(18)/'data/dev.jsonl']
def teach():
    raw=lines(e(93)/'data/train.jsonl');dev=course.assess_rows('dev')
    forbidden={shape(r['grid']) for r in dev}
    require(all('train' in r['name'] and shape(r['grid']) not in forbidden for r in raw),'dev overlap')
    families=sorted({r['family'] for r in raw})
    batches=[[course.enriched(dict(r,stage=6,group=i,geometry=shape(r['grid']))) for r in raw if r['family']==family] for i,family in enumerate(families)]
    require(len(batches)==10 and {len(g) for g in batches}=={100},'training families')
    return [r for cycle in zip(*batches) for r in cycle]
def moved(r,seed,radius):
    q=course.short_map(r,seed,radius)
    if not q:return None
    # Retain routing metadata for the course pools only. CourseRide.navigation_task
    # strips inherited skill labels before the first observation.
    return dict(r,**{k:v for k,v in q.items() if k!='exercise'})
def mixed():
    corpus=course.bank('train')
    return [([r for s,limits in enumerate(course.SIZES,1) for r in [x for x in corpus if x['stage']==s][:limits[min(i,len(limits)-1)]]],b) for b,i in enumerate((0,1,2,3,3),1)]
def low_pools():
    out=[]
    for current,n in mixed():
        variants=[v for r in current if (v:=moved(r,101001+n,(3,6,10,16,16)[n-1]))] if n>1 else []
        out.append((101001+n,[current,[],variants]))
    return out
def adaptive(bank,levels,size,step):
    prefix=bank[:size];sel=[]
    for r in prefix:
        u=levels.get(r['name'],2);radius=curriculum.BANDS[u]
        sel.append(r if radius>=r['shortest'] and u>=3 else (moved(r,101976,radius) or r))
    if step==7:return [course.bank('train'),[],sel]
    service=[v for j,row in enumerate(prefix) if (v:=service_example(row,('F','R')[(j//10+j%10)%2],101977))]
    return [sel,prefix,service]
def advance(pools,records,levels,size,step):
    if step==7:return [],size
    outcomes=collections.defaultdict(list)
    for r in records:outcomes[r['name']].append(r['success'])
    decisions=[]
    for r,t in zip(pools[1],pools[0]):
        name=r['name'];samples=outcomes[t['name']];num=len(samples);wins=sum(samples)
        require(num>0,name)
        before=levels.get(name,2)
        after=max(0,min(len(curriculum.BANDS)-1,before+(1 if 4*wins>=3*num else -1 if 4*wins<=num else 0)))
        levels[name]=after
        decisions.append(dict(name=name,task=t['name'],draws=num,wins=wins,before=curriculum.BANDS[before],after=curriculum.BANDS[after]))
    return decisions,curriculum.next_size(size,decisions,step,curriculum.EXPANSION)
def check():
    bank=teach();levels={};size=100
    reg=read(e(105)/'registration.json');out=[]
    for j in range(1,13):
        b=reg['blocks'][j-1];label=b['phase']
        folder=next((e(101)/label).glob(f'b{j if j<6 else j-5:03d}*'))
        if j<=5:seed,pools=low[j-1]
        else:
            seed=101970+(j-5)
            pools=adaptive(bank,levels,size,j-5)
            choices,size=advance(pools,lines(folder/'train.jsonl'),levels,size,j-5)
            if j<12:require(choices==read(folder/'map-decisions.json'),('decisions',j))
        sig=fingerprint(pools)
        print(j,seed,list(map(len,pools)),sig==b['signature'])
        if sig!=b['signature']:
            old=read(folder/'plan.json')
            for n,pool in zip(('current','review','short'),pools):
                ids=[r['name'] for r in pool]
                if old[n]!=ids:print(n,'id discrepancy')
                f=folder/('current-maps.json' if n=='current' else 'short-maps.json')
                if n!='review' and f.is_file():
                    for a,t in zip(pool,read(f)):
                        if a!=t:print(n,[(k,str(a.get(k))[:50],str(t.get(k))[:50]) for k in set(a)|set(t) if a.get(k)!=t.get(k)]);break
        out.append(dict(block=j,seed=seed,match=sig==b['signature'] and seed==b['seed'],sizes=list(map(len,pools)),signature=sig))
    require(all(v['match'] for v in out),'pool identities')
    save(X/'checks/schedule-history.json',dict(blocks=out,decisions=sum(a['sizes'][0] for a in out[5:11]),source=digest(Path(__file__))))
if __name__=='__main__':
    low=low_pools()
    check()
