"""Independent byte- and semantic-level accounting of actual learner openings and issued groups. CPU standard library only."""
from scope112 import *
import collections,zlib,itertools
BASE=X/'checks/issued'/digest(Path(__file__))[:10]
COHORT=X/'checks/pool-shift/b77f416551'
def checked(base,arm,t):
    wanted=read(base/'sync'/arm/(t+'.json'))
    root=base/arm/t
    contract=read(root/'contract.json')
    require(contract['registration']==digest(base/'registration.json') and contract['branch']==t,'registration')
    closed=[p for p in root.glob('gen-*')if (p/'COMMIT').is_file()]
    require(len(closed)==1,'ambiguous or no closed generation')
    where=closed[0];file=where/'receipt.json'
    require(digest(file)==(where/'COMMIT').read_text('ascii'),'receipt')
    meta=read(file)
    require(meta['identity']==contract and wanted==dict(key=meta['semantic'],**{k:meta[k]for k in ('parts','weights','tape','extra')}),'paired')
    require(sha(pack({k:v for k,v in meta.items()if k not in ('state','semantic')}))==meta['semantic'],'semantic')
    for f,k in [('state.pt','state'),('tape.bin','tape'),('extra.json','extra')]:
        require(digest(where/f)==meta[k],'bytes')
    raw=(where/'tape.bin').read_bytes()
    if contract.get('codec')=='zlib':raw=zlib.decompress(raw)
    return wanted,meta,raw,where
def tandem(base,t):
    a=checked(base,'A',t);b=checked(base,'B',t)
    require(a[0]==b[0] and a[2]==b[2] and a[1]['end']==b[1]['end'] and
            a[1]['identity']==b[1]['identity'],'A/B')
    return a
def oldtape(a,data):
    r=data[a]
    with (F/'runs'/a/'groups.jsonl').open('rb') as f:
        tape=b''.join(itertools.islice(f,r['groups']))
    require(sha(tape)==r['prefix'],'old prefix '+a)
    return [json.loads(row) for row in tape.splitlines()]
def pools():
    old=read(F/'train-pools.json');new=[]
    for arm in 'AB':
        p=X/'layout'/arm/'data.z'
        require(digest(p)==read(X/'layout/verified.json')['encoded'],'layout')
        new.append(json.loads(zlib.decompress(p.read_bytes()))['base'])
    require(new[0]==new[1],'course diff')
    a,b=({r['task_id']for y in maps.values()for r in y}for maps in [old,new[0]])
    return a-b,b-a
def measured(groups):
    counts=collections.Counter()
    for r in groups:
        counts.update(groups=1,rides=len(r['rides']),steps=sum(v['steps']for v in r['rides']),successes=r['wins'],
                      accepted=r['accepted'],varying=r['varying'],nonzero_advantage=any(x!=0 for x in r.get('adv',[])),
                      updates=r.get('applied',0),gradient_at_flush=bool(r.get('max_grad',0)))
    return dict(counts)
def attribution(rows,i):
    g=rows[i];d={k:g[k]for k in ('task','group','kind','wins','varying','accepted','adv')}
    if g['accepted']:
        j=next(j for j in range(i,len(rows)) if rows[j]['applied'])
        k=next((k+1 for k in range(i-1,-1,-1)if rows[k]['applied']),0)
        d.update(flush=rows[j]['group'],co_accepted=sum(r['accepted']for r in rows[k:j+1]),gradient_at_flush=rows[j]['max_grad'],
                 nonzero_advantage=any(v!=0 for v in g['adv']))
    return d
def source(base,a,spec,ledger,idx,lost,added):
    reg=spec['programs'][a];initial=reg[0]['origin']
    source,weights=spec['basis']['parents'].get(initial,('RANDOM-'+str(reg[0]['seed']),None))
    current=source;prefix=b'';cuts={}
    report=read(base/'A/reports'/(a+'.json'))
    require(report==read(base/'B/reports'/(a+'.json')) and len(report)==len(reg),'matched series')
    for i,c in enumerate(reg):
        t=a+'-'+str(c['budget'])
        sig,r,tape,_=tandem(base,t)
        cm=r['identity']
        require(cm['seed']==c['seed'] and cm['parent']==current and cm['prefix']==sha(prefix) and tape.startswith(prefix),'generation '+t)
        require(cm['config']==c and cm['budget']==c['budget'],'contract '+t)
        if i==0:
            initial_net=cm['options']['initial']
            if weights:require(initial_net==weights,'donor '+t)
        require(report[i]['key']==sig['key'] and report[i]['stage']==t,'report')
        require(all(report[i][k]==r['end'][k] for k in ('commands','groups','updates')),'counts')
        current=sig['key'];prefix=tape;cuts[str(c['budget'])]=dict(receipt=sig,actual=r['end'])
    records=[json.loads(line)for line in prefix.splitlines()]
    old=oldtape(a,idx)
    require(len(records)==r['end']['groups'] and records[-1]['commands']==r['end']['commands'],'length')
    require(all(g['task'] not in lost for g in records),'retired ID issued')
    changed=[i for i,(l,v) in enumerate(zip(old,records))if l['task']!=v['task']]
    changed_cmd=next((i+1 for i,(l,v)in enumerate(zip(old,records))if [r['commands']for r in l['rides']]!=[r['commands']for r in v['rides']]),None)
    current_ids=[i for i,v in enumerate(records)if v['task']in added]
    removed=[dict(group=g['group'],task=g['task'],accepted=g['accepted'],varying=g['varying'])for g in old if g['task'] in lost]
    check=ledger.get(a)
    bias=None
    if check and check['first']:
        q=check['first'];i=q['group']-1
        require(old[i]['task']==q['old'],'pool control')
        bias=dict(control=q,current=attribution(records,i)if i<len(records)else None)
        bias['agrees_with_frozen_feedback']=i<len(records)and q['new']==records[i]['task']
    out=dict(registered=cuts,actor=initial,initial=initial_net,parent=source,seed=reg[0]['seed'],physical=measured(records),
             old_physical=measured(old),common_length=min(len(old),len(records)),same_group_task=sum(1 for x,y in zip(old,records)if x['task']==y['task']),
             first_changed=attribution(records,changed[0]) if changed else None,first_command=changed_cmd,
             removed=removed,first_added=attribution(records,current_ids[0])if current_ids else None,
             added=measured([records[i]for i in current_ids]),pool_control=bias)
    if initial=='ppo':
        proof={}
        for arm in 'AB':
            files=read(base/arm/'reads'/(a+'.json'));stamp,meta,raw,root=checked(X/'ppo',arm,'fam4')
            require(meta['identity']['budget']==8192 and stamp['key']==source and stamp['weights']==weights,'PPO')
            require(name(root/'state.pt') in files and name(root/'tape.bin') in files,'own PPO')
            require(not any(f.startswith(name(X/'ppo'/('A'if arm=='B'else'B'))+'/')for f in files),'peer read')
            proof[arm]=dict(read_set=sha(pack(files)),file=name(root/'state.pt'),hash=meta['state'])
        out['ppo']=proof
    return out
def run(kind,partial=False):
    base=X/kind
    plan=read(base/'registration.json')['spec']
    require(plan['stage']==kind,'stage')
    h=read(COHORT/'verified.json')
    require(h['data']==digest(COHORT/'cases.json'),'teacher history')
    ledger=read(COHORT/'cases.json');idx=read(X/'resolved.json')['registrations']
    retired,added=pools();tags={}
    if not partial:require(read(base/'verified.json')['registration']==digest(base/'registration.json'),'end')
    for a in plan['order']:
        if partial and not all((base/s/'reads'/(a+'.json')).is_file()for s in 'AB'):continue
        dest=BASE/kind/(a+'.json')
        if not dest.is_file()or not partial:
            item=source(base,a,plan,ledger,idx,retired,added)
            save(dest,item)
        tags[a]=digest(dest)
    reports={t:read(BASE/kind/(t+'.json'))for t in tags}
    if kind=='head':
        a='grpo-g4-grpo-s95002-family-fixed'
        if a in reports and a+'-r2' in reports:
            for n0,row in reports[a]['registered'].items():
                other=reports[a+'-r2']['registered'][n0]
                require(row['actual']==other['actual']and all(row['receipt'][k]==other['receipt'][k]for k in ('parts','tape','weights','extra')),'replicate diverged')
    donor=[t for t,q in reports.items() if q['actor']=='ppo']
    if kind=='first' and not partial:require(len(donor)==2,'PPO')
    stats=dict(verified=len(tags),expected=len(plan['order']),donors=donor,seed03=sum(v['seed']==95003 for v in reports.values()),
                differing_first=sum(v['first_changed']is not None for v in reports.values()),added_draws=sum(v['added'].get('groups',0)for v in reports.values()),
                studied=sum(v['pool_control']is not None for v in reports.values()),
                agrees=sum(v['pool_control']is not None and v['pool_control']['agrees_with_frozen_feedback'] for v in reports.values()),
                commands=sum(v['physical']['steps']for v in reports.values()))
    if not partial:save(BASE/kind/'verified.json',dict(validator=digest(Path(__file__)),registration=digest(base/'registration.json'),reports=tags,stats=stats))
    print(name(BASE),kind,stats)
if __name__=='__main__':run(sys.argv[1],'partial'in sys.argv)
