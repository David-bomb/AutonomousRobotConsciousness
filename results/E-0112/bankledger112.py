"""H-11/20/26, M-28/36. Trace certificate, resource necessity and sample exposure separately."""
from scope112 import *
import cutlist112
import intakegate112 as extra,walkproof112 as rules,originrows112 as authors,servicerules112 as service
from collections import Counter,defaultdict
ENTRY=Path(__file__);BASE=X/'checks/training-path-coverage'/digest(ENTRY)[:10]
TRIAL=X/'checks/sampled-donor'/digest(X/'serviceintake112.py')[:10]/'live'
def board(row):
    g=rules.Arena(row)
    d=g.distance();r=g.least(d)
    require((d,r)==(row['shortest'],row['feasible_length']) and r is not None,'comparison geometry')
    off={}
    for s in ('F','R','FR'):
        trial=rules.Arena(row)
        for k in s:trial.map=trial.map.replace(k,'.')
        off[s]=trial.least(d)
    need=''.join(k for k in 'FR'if off[k]is None)
    require(set(need)=={s for s,n in [('F',g.fuel),('R',2*g.health)]if r>n},'necessity')
    require((off['FR']is None)==bool(need) and (d==r or need),'reachability')
    return dict(name=row['name'],family=row['family'],direct=d,minimum=r,disabled=off,mandatory=need,
       category='detour'if r>d else 'on_path'if need else 'optional')
def trip(t,row,position,fact):
    v=position['record']
    rules.audit(rules.Arena(row),v,(fact['direct'],fact['minimum']))
    require(v['success']and set(fact['mandatory'])<=set(v['services']),'invalid winner')
    return dict(commands=sha(v['commands'].encode()),path=sha(pack(v)),services=v['services'],cost=v['penalty'],steps=v['steps'],
        excess=v['steps']-fact['minimum'],source=position['source'],locator=position.get('locator'))
def marker(path):
    item=read(path/'verified.json')
    require(digest(path/'registration.json')==item['registration'],'receipt')
    return digest(path/'verified.json')
def signed(path,doc='verified.json'):
    x=read(path/doc)
    for n,h in x['inputs'].items():require(digest(D/n)==h,'changed '+n)
    return x
def first():
    bank=authors.training('pool-before-remaining')['best']
    report=extra.verified('unseen');data,_=extra.paired_payload(X/'unseen')
    require(report['allow'],'needs admitted supplement')
    report2=read(TRIAL/'verified.json');require(report2['choices']==digest(TRIAL/'choices.json') and
       report2['source']==digest(X/'unseen/verified.json'),'selection proof')
    choices=read(TRIAL/'choices.json')
    require(choices.keys()==data['best'].keys()and not choices.keys()&bank.keys(),'addition')
    paths=[ENTRY,Path(cutlist112.__file__),Path(extra.__file__),Path(rules.__file__),Path(authors.__file__),X/'lengths112.py',
       X/'layout/verified.json',extra.BASE/'unseen/verified.json',X/'pool-before-remaining/verified.json',TRIAL/'verified.json',TRIAL/'choices.json']
    cfg=save(BASE/'registration.json',dict(inputs={name(q):digest(q)for q in paths},scope='Only 960 native train tasks. Disable each service without moving walls. Inspect all 32 completed draws for each of the three donors.'))
    rows={r['task_id']:r for r in rules.curriculum()['family']['native']}
    records={};summary=defaultdict(Counter);samples=defaultdict(Counter)
    require(len(rows)==960 and set(data['files'])==set(rows)-set(bank),'coverage')
    for t,row in rows.items():
        f=board(row);c=f['category'];s=summary[c]
        s.update(population=1,available=int(t in bank),additional=int(t in choices))
        if t in bank:f.update(selected=trip(t,row,bank[t],f),stage='initial')
        else:
            p=X/'unseen/A/tasks'/(t+'.json');require(digest(p)==data['files'][t],'draw record')
            units=read(p);winners={}
            for name_,group in units.items():
                successful=[j for j,x in enumerate(group)if x['success']]
                winners[name_]=successful
                samples[c+'_'+name_].update(rides=len(group),wins=len(successful),tasks=int(bool(successful)),
                    initial_tasks=int(any(j<16 for j in successful)),terminal=int(any(j>=16 for j in successful)))
            f.update(winners=winners)
            if t not in choices:
                require(not any(winners.values()),'missing selection');f['stage']='remaining'
            else:
                z=choices[t];position=data['best'][t];a,j=position['locator']
                require(z['by']==a and z['replicate']==j and position['record']==units[a][j],'witness')
                f.update(selected=trip(t,row,position,f),stage='unseen',role=a,without_service=z['status'])
                samples[c+'_'+a].update(chosen=1,only=int(z['status']=='only'),different=int(z['status']=='route'))
        records[t]=f
    require(summary['detour']['population']==62 and sum(x['additional']for x in summary.values())==report['added'],'native population')
    out=dict(inputs={name(BASE/'registration.json'):cfg,**read(BASE/'registration.json')['inputs']},
       board=save(BASE/'first.json',records),totals=summary,samples=samples)
    print(name(BASE),save(BASE/'sampled.json',out),{k:dict(v)for k,v in summary.items()})
    print({k:dict(v) for k,v in samples.items()if k.startswith('detour')})
def cover():
    s=signed(BASE,'sampled.json');require(s['board']==digest(BASE/'first.json'),'map census')
    table=read(BASE/'first.json')
    rows={r['task_id']:r for r in rules.curriculum()['family']['native']}
    inventory=authors.training('inventory')['best']
    reverse=extra.verified('returning')
    src=extra.backward.BASE/'live';test=read(src/'verified.json')
    require(test['proof']==digest(src/'cases.json')and test['accepted']==reverse['allow'],'joint admission')
    stats=read(src/'cases.json');back=extra.paired_payload(X/'returning')[0]if reverse['allow']else None
    totals=defaultdict(Counter);sources=defaultdict(Counter)
    for t,v in table.items():
        step=v['stage'];kind=v['category'];q=totals[kind]
        if step=='remaining':
            if t in stats:v['backwards_possible']=stats[t]['backward'][1] is not None
            if t in inventory:
                require(back and inventory[t]==back['best'][t]and t in stats,'admission')
                v['selected']=trip(t,rows[t],inventory[t],v)
                v['stage']='forward'if stats[t]['counts']['direct']else 'reversed'
                if v['stage']=='reversed':require(stats[t]['counts']['new'] and v['backwards_possible'],'invalid inversion')
        else:require(inventory.get(t) and v['selected']==trip(t,rows[t],inventory[t],v),'upstream drift')
        q.update([v['stage']])
        if t in inventory:
            q.update(available=1)
            sources[v['selected']['source']][kind]+=1
    require(sum(v['available']for v in totals.values())==len(inventory)==sum('selected'in v for v in table.values()),'partition')
    inputs=[BASE/'sampled.json',BASE/'first.json',src/'verified.json',src/'cases.json',extra.BASE/'returning/verified.json',X/'inventory/verified.json',ENTRY]
    paths={name(f):digest(f) for f in inputs}
    print(name(BASE),save(BASE/'inventory.json',dict(inputs=paths,detail=save(BASE/'pool.json',table),totals=totals,source=sources,
        inventory=sha(pack(inventory)))),{k:dict(v)for k,v in totals.items()})
def effects(label,home,table,rows,pool,allow):
    payload,v=extra.ordinary(home)
    spec=read(home/'registration.json')['spec']
    require(spec['train_cuts']==digest(cutlist112.LIMITS),'registration')
    last=payload['final'];delta=last['delta']
    affected=set(last['before'])
    require(affected=={t for t,q in pool.items()if q['source']=='online' and q['locator'][0]in spec['removed']},'direct winners')
    require(set(payload['replacements'])==set(delta['changed']) and set(payload['unmeasured'])==set(delta['gone']),'removal')
    from corridor112 import narrow
    results={}
    for t in affected:
        primary=table[t]['selected'];old=last['before'][t]
        require(primary['commands']==old['commands']and old['locator']==primary['locator'],'parent')
        entry=dict(kind='unchanged' if t not in payload['unmeasured']else 'gone',source=primary['locator'][0],ticket=label)
        if t in payload['replacements']:
            z=payload['replacements'][t];a=rules.Arena(rows[t])
            w=trip(t,rows[t],z,table[t])
            require(w['commands']==last['after'][t]['commands']and w['commands']!=primary['commands'],'substitution')
            first=service.shape(narrow(a,pool[t]['record']));second=service.shape(narrow(a,z['record']))
            entry.update(kind='changed',saved=w['steps']-primary['steps'],geometry=first,alternative=second,
                approved=first in allow,alternative_approved=second in allow,same=first==second,alternative_record=w)
        results[t]=entry
    return results
def joined():
    import corridor112 as corr,sideorigin112 as attr
    import excluded112 as road,quotaeffect112 as quota
    spec=signed(BASE,'inventory.json');require(spec['detail']==digest(BASE/'pool.json'),'input')
    table=read(BASE/'pool.json');pool=authors.training('inventory')['best']
    rows={r['task_id']:r for r in rules.curriculum()['family']['native']}
    root=attr.BASE/'live';record=read(root/'verified.json');p=root/'issued.json'
    require(record['inventory']==spec['inventory']==sha(pack(pool))and record['by_task']==digest(p),'stream')
    issued=read(p)
    eligibility=corr.service.SIDE/'eligibility.json';control=read(corr.OUT/'live/verified.json')
    require(control['control']==digest(eligibility),'frozen geometry')
    shapes=set(read(eligibility)['shapes'])
    extras={'endpoint':road.AFFECT,'suffix':quota.NEW}
    changes={k:effects(k,home,table,rows,pool,shapes)for k,home in extras.items()}
    accounting=defaultdict(Counter);witness={}
    for t,z in table.items():
        if 'selected'not in z:require(t not in issued,'no witness');continue
        row=z['selected'];source=z['stage'];a=issued.get(t)
        tags=['all','stage:'+source,'skill:'+z['category'],'input:'+row['source']]
        if source=='unseen':
            tags+=['sample:'+z['role'],'sample:'+z['role']+':'+z['category'],'sample-mode:'+z['without_service']]
        if a:
            require(a['journey']==row['path']and a['commands']==row['commands']and a['locator']==row['locator'],'teacher mapping')
            tags.append('direct'if 'direct'in a['labels']else'corridor')
        for label,info in changes.items():
            if t not in info:continue
            u=info[t];tags.extend([label,label+':'+u['kind']])
            if u['kind']=='changed':
                tags.append(label+':'+('same-geometry'if u['same']else'different-geometry'))
                if not u['alternative_approved']:tags.append(label+':no-alternative-certificate')
        for k in tags:
            item=accounting[k];item.update(available=1)
            if a:item.update(labels=1,helpful=int('positive'in a['labels']),protective=int('protective'in a['labels']),hits=a['hits'])
        if a:witness[t]=dict(tags=tags,hits=a['hits'],branch=row['source'],orientation=a['decision'])
    total=accounting['all']
    require(total['labels']==len(issued) and total['hits']==49152 and total['available']==len(pool),'exposures')
    files=[ENTRY,BASE/'inventory.json',BASE/'pool.json',root/'verified.json',p,eligibility,corr.OUT/'live/verified.json',
           Path(service.__file__),Path(corr.__file__),*[d/'verified.json'for d in extras.values()]]
    result=dict(inputs={name(f):digest(f)for f in files},sources=accounting,issued=save(BASE/'issued.json',witness),
        variants=save(BASE/'exclusions.json',changes),
        limit='Counts for actual labels only. Removing donors fixes remaining proposals. No hypothetical route carries attribution to a new policy gradient.')
    print(name(BASE),save(BASE/'verified.json',result),{k:dict(v)for k,v in accounting.items()if k in ('all','suffix','endpoint','skill:detour','sample:service','direct')})
if __name__=='__main__':{'sample':first,'inventory':cover,'issued':joined}[sys.argv[1]]()
