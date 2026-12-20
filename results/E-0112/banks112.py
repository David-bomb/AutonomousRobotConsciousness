from online112 import *
import frontier_data as frontier
from protocol import identity
def first_pools(blocks):
    pools={str(i):{} for i in range(1,7)};pools['short']={}
    valid=course.assess_rows('dev');forbid={shape(r['grid']) for r in valid}
    rejected={}
    for seed,(cur,prior,short) in blocks:
        for rows,aux in ((cur+prior,False),(short,True)):
            for r in rows:
                require('train' in r['name'],'not train')
                t=identity(r)
                bucket=pools['short' if aux else str(r.get('stage',1))]
                if t in bucket or t in rejected:continue
                require(shape(r['grid']) not in forbid,'dev overlap')
                l=course.CourseRide(r).shortest
                if l is None:rejected[t]='unreachable';continue
                bucket[t]=dict(r,task_id=t,feasible_length=l)
    return {k:list(v.values()) for k,v in pools.items()},rejected
def make_frontier(allowed):
    # Keep only the historically released 960 native training IDs. Never construct or evaluate the excluded split.
    groups=defaultdict(list);pools={k:[] for k in frontier.BANDS}
    for r in teach():groups[r['family']].append(r)
    for family,orig in sorted(groups.items()):
        parents=list(orig);random.Random('E103/frontier-geometry/'+family).shuffle(parents)
        for i,row in enumerate(parents):
            if identity(row) not in allowed:continue
            for k,v in frontier.examples(row,i):pools[k].append(v)
    require(set(r['task_id'] for r in pools['native'])==set(allowed) and len(allowed)==960,'native ids')
    return pools
def retry_set(pools):
    ids=[]
    for band in frontier.BANDS:
        by_family=defaultdict(list)
        for r in pools[band]:by_family[r['family']].append(r)
        for family,rows in sorted(by_family.items()):
            chosen=random.Random(f'E103-hard-start/{family}/{band}').sample(rows,12)
            ids.extend([band,r['task_id']] for r in chosen)
    require(len(ids)==len({t for k,t in ids})==720,'Retry cohort')
    return ids
def historical():
    native=read(F/'family-frontier/train.json')
    allowed=[r['task_id'] for r in native['native']]
    p=make_frontier(set(allowed))
    require(p==native,'training-only frontier')
    ids=retry_set(p)
    require(ids==read(F/'greedy-retry/registration.json')['tasks'],'retry order')
    low=low_pools();bank=teach();levels={};size=100
    for step in range(1,8):
        pools=adaptive(bank,levels,size,step);low.append((101970+step,pools))
        _,size=advance(pools,lines(e(101)/'grpo-adaptive-distance'/f'b{step:03d}'/'train.jsonl'),levels,size,step)
    base,rejected=first_pools(low)
    require(base==read(F/'train-pools.json'),'pilot pools')
    rec=dict(native=allowed,retry=ids,base=sha(pack(base)),front=sha(pack(p)),source=digest(Path(__file__)),rejected=rejected)
    print('historical',save(X/'checks/training-ids.json',rec),len(ids),len(allowed))
if __name__=='__main__':historical()
