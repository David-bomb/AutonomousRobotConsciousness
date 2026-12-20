"""Physical interventions for X23, explicit separation of shifted goals from required service deviations."""
from scope112 import *
import collections,zlib,numpy as np
import walkproof112 as motion
import quartetuse112 as issued
import reissue112 as check
HERE=Path(__file__);BASE=X/'checks/goal-diversity'/digest(HERE)[:10]
STORE=X/'extensions/goals'
SOURCE=X/'experience'
FIRST=X/'teachers/first'
ACTORS=['goal-count-one-extra','goal-count-all-extra']
def packed(p,hash_):
    raw=p.read_bytes();require(sha(raw)==hash_,name(p));return json.loads(zlib.decompress(raw))
def initial(g,tape):
    for a in tape:
        i=int(a)
        if g.moves(g.a)[i]!=g.a:return i
    raise ValueError('stationary')
def measure():
    r=issued.verified(STORE);p=issued.verified(SOURCE);pair=issued.verified(FIRST)
    prior=issued.added('goal')[3];native={u['task_id']:u for u in motion.curriculum()['family']['native']}
    key=save(BASE/'registration.json',dict(tool=digest(HERE),minimum=digest(X/'lengths112.py'),
        replay=digest(Path(motion.__file__)),bank=r['raw'],parents=p['detail']['data'],teacher=pair['result'],
        archived_code=digest(F/'achieved_goal_diversity.py'),added=len(prior),scope='Only matched training goals with equal radius. No dev.'))
    for arm in 'AB':
        files=FIRST/arm/'result.json';require(digest(files)==pair['result'],'teacher')
        teacher=read(files)['files']
        root=STORE/arm
        book=packed(root/'data.z',r['encoded'])
        extra=packed(root/'sources.z',r['detail']['inputs'])
        base=packed(SOURCE/arm/'selected.z',p['detail']['data'])['goals']
        for j,c in enumerate(book['shards']):require(digest(root/'part'/f'{j:04}.npz')==c['file'],'material')
        for t in extra:require(digest(FIRST/arm/'tasks'/(t+'.json'))==teacher[t],'changed teacher')
    index={};sums=collections.Counter();parents=set();families=set();groups={}
    lengths={};counts=collections.Counter()
    for t,alternatives in extra.items():
        src=native[t];a=motion.Arena(src)
        d=a.distance();dist={a.b:0};queue=collections.deque([a.b])
        while queue:
            i=queue.popleft()
            for u in a.moves(i):
                if u not in dist:dist[u]=dist[i]+1;queue.append(u)
        require(dist[a.a]==d,'symmetric movement')
        stock=read(FIRST/'A/tasks'/(t+'.json'))['base']['new']
        trips=[stock['greedy'],*stock['sampled']]
        for target,choices in alternatives.items():
            ref=base['sources'][target]
            require(ref['task']==t and choices['length']==ref['geometric'] and target not in groups,'parent')
            require(choices['original_heading']==initial(a,ref['audit_commands']),'reference heading')
            ids=[];moved=False
            for offer in choices['extra']:
                ex=offer['task'];aid=ex['task_id'];g=motion.Arena(ex)
                require(aid not in index and aid not in base['sources']and a.a==g.a and
                    (src['fuel'],src['health'],src['geometry'])==(ex['fuel'],ex['health'],ex['geometry']) and
                    a.map.replace('B','.')==g.map.replace('B','.'),'unrelated geometry')
                local=g.distance();h=g.least(local)
                require(local==h==choices['length']==ex['shortest']==ex['feasible_length'],'not matched')
                rec=offer['record'];motion.audit(g,rec,(local,h))
                require(rec['success'] and rec['commands']==trips[offer['ride']]['commands'][:offer['step']],'not witnessed')
                heading=initial(g,rec['commands']);changed=heading!=choices['original_heading'];moved|=changed
                apart=dist[g.b]+local>d
                require(apart==offer['off_geodesic']and heading==offer['first'],'classification')
                index[aid]=dict(parent=t,source=target,distance=h,additional=target in prior,off_route=apart,
                                changed_heading=changed,on_path_service=h>min(g.fuel,2*g.health))
                counts.update({k:int(index[aid][k])for k in ('additional','off_route','changed_heading','on_path_service')})
                lengths[aid]=rec['steps'];ids.append(aid)
                parents.add(t);families.add(src['family'])
            require(ids==book['options'][target] and len(ids)<=3,'alternatives')
            sums.update(strata=1,matched=int(bool(ids)),extras=len(ids),new_heading=int(moved),
                        three=int(len(ids)==3),commands=sum(lengths[k]for k in ids))
            groups[target]=ids
    require(sums==r['detail']['details'] and set(groups)==set(base['sources']) and
            book['ids']==sorted(index)and[ lengths[t]for t in book['ids']]==book['lengths'],'demographics')
    require(sums['matched']>=150 and len(parents)>=100 and len(families)>=6 and sums['new_heading']>=50,'support')
    evidence=dict(registration=key,counts=sums,more=counts,parents=len(parents),families=sorted(families),
                items=save(BASE/'candidates.json',index),off_route_is_not_service=True)
    save(BASE/'verified.json',evidence);print(name(BASE),evidence)
def draws():
    rec=issued.verified(BASE);idx=read(BASE/'candidates.json')
    require(rec['items']==digest(BASE/'candidates.json') and read(BASE/'registration.json')['tool']==digest(HERE),'targets')
    b=packed(STORE/'A/data.z',issued.verified(STORE)['encoded'])
    edges=np.r_[0,np.cumsum(np.repeat(b['lengths'],8))];runs={}
    for actor in ACTORS:
        f=issued.DRAWS/(actor+'.json');p=read(f);root=X/'preparations'/actor
        require(p['registration']==issued.verified(root)['registration']and p['check']==digest(X/'drawproof112.py'),'verified draws')
        offset=p['sizes']['native_n']+p['sizes']['goal_n'];stats=collections.Counter();sets=set();targets=set();sources=set()
        eligibility={v[0]for v in b['options'].values()if v}if actor.endswith('one-extra')else set(idx)
        for tag,z in p['batches'].items():
            sig,m,body=check.paired_read(root,tag);require(sig['key']==z['key'],'handoff')
            all_=np.array([json.loads(l)['indices'] for l in body.splitlines()],dtype='<i8')
            require(sha(all_.tobytes())==z['manifest']and m['identity']['inputs']==p['inputs'],'actual')
            sel=all_[:,48:];changed=sel[sel>=offset]-offset;require(np.all(changed<edges[-1]),'overflow')
            places=np.searchsorted(edges[1:],changed,side='right')//8
            for j,n in enumerate(np.bincount(places)):
                if not n:continue
                k=b['ids'][j];r=idx[k];targets.add(k);sources.add(r['parent']);sets.add(r['source'])
                stats.update({flag:int(n)*int(r[flag])for flag in ('additional','off_route','changed_heading','on_path_service')})
            stats.update(drawn=sel.size,replaced=len(changed),batches=len(all_))
        require(targets<=eligibility,'invalid reference')
        runs[actor]=dict(source=digest(f),allowed=len(eligibility),seen=len(targets),families_of_goals=len(sets),parents=len(sources),count=stats)
    save(BASE/'consumed.json',dict(source=digest(BASE/'verified.json'),actors=runs))
    print(name(BASE),runs)
if __name__=='__main__':{'check':measure,'draws':draws}[sys.argv[1]]()
