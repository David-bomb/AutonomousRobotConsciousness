"""M-11/H-04. Same training task and action after identical complete prefixes, versus a changed set of inputs."""
from scope112 import *
import cutlist112
import forkphysics112 as f
from collections import Counter,defaultdict
ENTRY=Path(__file__);BASE=X/'checks/fork-change'/digest(ENTRY)[:10]

def counts(t):
    return dict(trips=1,commands=len(t['commands']),success=int(t['success']),refuel=t['refuels'],repair=t['repairs'],**{t['status']:1})
def common(x,y):
    return next((i for i,(l,r) in enumerate(zip(x,y))if l!=r),min(len(x),len(y)))
def get(part,n):
    root,arms,doc,tapes,spans,mask,labels=part
    paths=[root/arm/'rides'/(str(n)+'.json')for arm in arms]
    for p in paths:require(digest(p)==doc['blocks'][str(n)] and read(p)['hash']==digest(p.with_suffix('.z')),'payload')
    traces,_=f.finish.oldfile(paths[0].with_suffix('.z'))
    l,h=spans[n]
    require(len(traces)==int(mask[l:h].sum()),'size')
    data={(j,a):r for j,a,r in traces}
    require(len(data)==len(traces),'duplicate alternative')
    return tapes[n],data
def report(k):
    src=[f.BASE/side/k for side in ('hist','live')];info=[]
    for p in src:
        x=read(p/'verified.json')
        require(x['registration']==digest(p/'registration.json')and x['cases']==digest(p/'maps.json'),'physics check first')
        info.append(x)
    maps=f.rules.curriculum()['family']['native']
    book=BASE/k
    reg=f.rows.pin(book,dict(key=k,match='Same train ID, all commands before divergence identical, same alternative command. Exclude all later forks.'),
            [ENTRY,f.ENTRY,Path(cutlist112.__file__),*[d/'verified.json'for d in src],X/'layout/verified.json'])
    batches=[f.get(k,hist)for hist in (True,False)]
    require(all(b[2]['panel']['inputs']==sha(pack(maps)) for b in batches),'training maps')
    by=defaultdict(Counter);basis=Counter();shared=Counter();out={};transitions=Counter();primary=Counter()
    for i,mp in enumerate(maps):
        (a,L),(b,R)=[get(p,i)for p in batches]
        stem=common(a['commands'],b['commands'])
        require(a['name']==b['name']==mp['name'] and 'train'in mp['name'],'paired name')
        if stem==min(a['steps'],b['steps']):require(a==b,'different terminal')
        status=('won' if a['success']else'lost')+'_'+('won' if b['success']else'lost')
        by[status]['maps']+=1
        primary.update(same=a==b,first_change=not stem,original=a['success'],new=b['success'])
        matched={p for p in L.keys()&R.keys() if p[0]<=stem}
        point=Counter()
        for side,bank in [('old',L),('new',R)]:
            for loc,t in bank.items():
                values={side+'_'+key:v for key,v in counts(t).items()}
                by[status].update(values);basis.update(values);point.update(values)
                if loc in matched:shared.update(values)
        for pos,action in matched:
            before,after=L[(pos,action)],R[(pos,action)]
            require(before['commands'][:pos+1]==after['commands'][:pos+1]==a['commands'][:pos]+str(action),'different action')
            if before['commands']==after['commands']:require(before==after,'unequal physical result')
            shared.update(matches=1,identical=before==after,changed_reward=before['actual_return']!=after['actual_return'],
                gained=not before['success'] and after['success'],lost=before['success'] and not after['success'],
                same_next=before['commands'][pos+1:pos+2]==after['commands'][pos+1:pos+2])
            transitions[before['status']+'_'+after['status']]+=1
        out[mp['task_id']]=dict(name=mp['name'],base=status,prefix=stem,summary=point,matches=len(matched),
              delta=point['new_commands']-point['old_commands'],common_delta=sum(R[t]['steps']-L[t]['steps']for t in matched))
    for side,item in zip(('old','new'),info,strict=True):
        values=item['traces']
        require(all(basis[side+'_'+key]==values.get(source,0)for key,source in (
            ('commands','steps'),('success','success'),('trips','rides'),('refuel','refuels'),('repair','repairs'),('LIMIT','LIMIT'))),'counts')
        require(shared[side+'_trips']==shared['matches'],'pairs')
    delta=basis['new_commands']-basis['old_commands']
    cases={n:d['new_commands']-d['old_commands']for n,d in by.items()}
    difference=shared['new_commands']-shared['old_commands']
    require(sum(cases.values())==sum(e['delta']for e in out.values())==delta and
        sum(e['common_delta']for e in out.values())==difference and
        sum(transitions.values())==shared['matches'] and shared['gained']-shared['lost']==shared['new_success']-shared['old_success'],'decomposition')
    print(name(book),save(book/'verified.json',dict(registration=reg,all=basis,parents=primary,classes=by,common=shared,
           total_delta=delta,delta_by_base=cases,common_delta=difference,composition_delta=delta-difference,
           transitions=transitions,index=save(book/'by-task.json',out),
           scope='Historical and fresh actors differ. Command decomposition is descriptive. No direct comparison on unseen tasks.')),
         delta,cases,dict(shared),flush=True)
if __name__=='__main__':
    f.rows.cpu_only()
    for key in sys.argv[1:]:report(key)
