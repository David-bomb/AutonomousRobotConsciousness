"""Replay old schedule observations exactly until each independently produced pool selects another physical problem."""
from pool_effect112 import *
import pool_effect112 as pe
def analyze():
    root=PE/digest(Path(__file__))[:10]
    previous=PE/digest(Path(pe.__file__))[:10]
    meta=read(previous/'verified.json')
    require(digest(previous/'result.json')==meta['result'],'frozen drift table')
    hist=read(previous/'result.json')['branches']
    spec=dict(scope='old outcomes only up to the first changed assignment, no post-change trajectory assumed',
        criterion='physical task ID and issue kind under equal seed, same branch prefix',source=meta)
    reg=pin(root,spec,[Path(__file__),Path(pe.__file__),F/'train-pools.json',X/'resolved.json',X/'sources112.py',X/'retry112.py',*RETRY_CODE])
    sources=read(X/'resolved.json')['registrations']
    layout=bundle(LAYOUT,'A')[0]
    prior=dict(layout,base=read(F/'train-pools.json'))
    custom_recent()
    table={};exposure={};axes=Counter()
    for key,seq in hist.items():
        if not seq['statistics'].get('bucket'):continue
        row=sources[key];cfg=blocks(row)[0]
        q1,r1=configure(cfg,prior,None)
        q2,r2=configure(cfg,layout,None)
        for q in (q1,q2):choose(q,cfg,None)
        first=None;missing=[];aliased=[];equal=0
        with (F/'runs'/key/'groups.jsonl').open('rb') as f:
            h=hashlib.sha256()
            for n in range(1,row['groups']+1):
                line=f.readline();h.update(line);z=json.loads(line)
                t,kind=q1.next()
                require((z['task'],z['kind'])==(t,kind),'historical schedule '+str((key,n,z['kind'],kind,z['task'][:10],t[:10])))
                if t not in r2:
                    rewards=[r['actual_return'] for r in z['rides']]
                    missing.append(dict(group=n,task=t,kind=kind,wins=z['wins'],accepted=z['accepted'],spread=max(rewards)-min(rewards)))
                elif r1[t]!=r2[t]:
                    fields=sorted(a for a in r1[t].keys()|r2[t].keys() if r1[t].get(a)!=r2[t].get(a))
                    require(set(fields)<={'name','blocked_heading'},'ambiguous task')
                    aliased.append(dict(group=n,task=t,kind=kind,fields=fields))
                if first is None:
                    u,src=q2.next()
                    if (u,src)!=(t,kind):first=dict(group=n,old=t,new=u,original_pool=kind,current_pool=src)
                    else:equal+=1
                for q in ([q1] if first else [q1,q2]):
                    if hasattr(q,'observe_group'):q.observe_group(kind,z['wins'],len(z['rides']))
                    if z['wins']!=len(z['rides']):q.weak.add(t)
            require(h.hexdigest()==row['prefix'] and z['commands']==row['actual'],'old boundary')
        require(len(missing)==seq['statistics'].get('missing',0) and len(aliased)==seq['statistics'].get('record_changed',0),'classification')
        table[key]=dict(seed=cfg['seed'],prior=row['prefix'],same=equal,first=first,missing=missing,aliases=aliased)
        if first:axes[str(first['group'])]+=1
    summary=dict(queued=len(table),different=sum(bool(v['first']) for v in table.values()),positions=axes,
        aliases=sum(len(v['aliases']) for v in table.values()),missing=sum(len(v['missing']) for v in table.values()),
        varying=sum(r['spread']>0 for v in table.values() for r in v['missing']))
    require(summary['queued']==meta['totals']['uses_bucket'],'changed classes')
    save(root/'verified.json',dict(registration=reg,data=save(root/'cases.json',table),summary=summary));print(name(root),summary)
if __name__=='__main__':analyze()
