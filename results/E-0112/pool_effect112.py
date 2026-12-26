"""H-14. Distinguish a changed task, draw slot, metadata alias and a changed but unissued bank."""
from sources112 import *
import trace112
PE=X/'checks/pool-shift'
def delta(left,right):
    l={r['task_id']:r for r in left};r={v['task_id']:v for v in right}
    a=sorted(l.keys()&r.keys())
    diff={t:sorted(k for k in (l[t].keys()|r[t].keys()) if l[t].get(k)!=r[t].get(k)) for t in a if l[t]!=r[t]}
    return dict(old=len(left),new=len(right),lost=sorted(l.keys()-r.keys()),added=sorted(r.keys()-l.keys()),changed=diff,
                equal_slots=sum(u['task_id']==v['task_id'] for u,v in zip(left,right)),
                order=fingerprint([q['task_id'] for q in left])==fingerprint([q['task_id'] for q in right]),unique=[len(l),len(r)])
def aliases(base):
    hits=defaultdict(list)
    for k,g in base.items():
        for r in g:
            require(identity(r)==r['task_id'],'task id')
            hits[r['task_id']].append((k,r))
    shared=[z for z in hits.values() if len(z)>1];changes=Counter()
    for z in shared:
        prior=z[-1][1]
        for k,r in z[:-1]:
            dif=tuple(sorted(t for t in prior.keys()|r.keys() if prior.get(t)!=r.get(t)))
            require(set(dif)<={'name','blocked_heading'},'conflicting state '+str(dif))
            changes[','.join(dif) or 'identical']+=1
    return dict(overlap=len(shared),pairs=changes)
def history():
    data=read(X/'resolved.json')['registrations'];layout,proof=bundle(LAYOUT,'A')
    require(bundle(LAYOUT,'B')[1]==proof,'maps')
    old,excluded=first_pools([(s,p) for s,p,d in trace112.original()])
    old_json=read(F/'train-pools.json')
    require(old==old_json and layout['family']==read(F/'family-frontier/train.json'),'archive pool order')
    result={'base':{},'aliases':{},'derived':{},'branches':{},'coverage':{}}
    new=layout['base']
    for k,raw in old.items():result['base'][k]=delta(raw,new[k])
    for key,v in [('old',old),('new',new)]:
        result['aliases'][key]=dict(base=aliases(v),family=aliases({**v,**layout['family']}))
    bridges={};fullold=dict(old);fullnew=dict(new)
    for k in ('obstacle-bridge','service-bridge'):
        before=produce(k,old);after=layout['extra'][k]
        require(before.keys()==after.keys(),'bridge names')
        result['derived'][k]={t:delta(before[t],after[t]) for t in before}
        fullold.update(before);fullnew.update(after)
    labels={k:v for k,v in fullold.items() if v!=fullnew[k]}
    print('affected',[(k,len(x),len(fullnew[k])) for k,x in labels.items()],flush=True)
    fullold.update(layout['family']);fullnew.update(layout['family'])
    base0=rows_of(old);base1=rows_of(new)
    oldrows=rows_of(fullold);newrows=rows_of(fullnew)
    grouped=defaultdict(Counter)
    for i,(tag,entry) in enumerate(data.items()):
        cfg=entry['contracts'][0][-1];kind=cfg.get('course') or 'ordinary'
        row0,row1=(base0,base1) if kind in ('ordinary','leader-transfer','eight-starts','temperature-050') else (oldrows,newrows)
        stats=Counter();first={};issued=Counter()
        h=hashlib.sha256()
        with (F/'runs'/tag/'groups.jsonl').open('rb') as f:
            for n in range(1,entry['groups']+1):
                line=f.readline();h.update(line);z=json.loads(line)
                require(n==z['group'],'order')
                k=z['kind'];task=z['task'];issued[k]+=1
                states=dict(bucket=k in labels,missing=task in row0 and task not in row1,
                            record_changed=task in row0 and task in row1 and row0[task]!=row1[task])
                if states['missing']:states['accepted_missing']=z['accepted']
                for s,t in states.items():
                    if t:
                        stats[s]+=1
                        if s not in first:first[s]=dict(group=n,task=task,kind=k)
            require(h.hexdigest()==entry['prefix'] and z['commands']==entry['actual'],'prefix '+tag)
        columns=dict(groups=n,branches=1,uses_bucket=int(bool(stats['bucket'])),has_missing=int(bool(stats['missing'])))
        grouped[kind].update(stats);grouped[kind].update(columns)
        result['branches'][tag]=dict(kind=kind,issued=issued,first=first,statistics=stats,prefix=h.hexdigest())
        if i%32==0:print(utc(),i,flush=True)
    result['coverage']=dict(grouped)
    total=sum(grouped.values(),Counter())
    require(total['branches']==len(data)==161,'branch census')
    return result,total
if __name__=='__main__':
    root=PE/digest(Path(__file__))[:10]
    spec=dict(scope='all 161 historical prefixes at documented cutoffs. A task may occur under several labels. Missing describes old IDs, not counterfactual gradients.',
              layout=digest(LAYOUT/'verified.json'))
    key=pin(root,spec,[Path(__file__),Path(trace112.__file__),F/'train-pools.json',F/'family-frontier/train.json',X/'resolved.json',X/'curricula112.py',X/'banks112.py',X/'early/registration.json'])
    report,total=history()
    print(name(root),total)
    save(root/'verified.json',dict(registration=key,result=save(root/'result.json',report),totals=total))
