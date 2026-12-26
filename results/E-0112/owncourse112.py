"""H-01. First differing block, three distance schedules with equal episode quota and the same verified B06."""
from validate_groups112 import *
import early112 as train
import history112,itertools
def home():return X/'checks/own-course'/digest(Path(__file__))[:10]
def common():
    setup()
    check=tracked()/'B06.json';report=read(check)
    require(report['first'] is None and report['historical_queue'] and report['retries'] and all(report['strict_state'].values()),'strict common initial')
    t,r=contract_of(U,'A','B06','commands',8192)
    m,st,tape,info=load(U/'A/B06',t)
    require(r==report['proof']==receipt(m),'B06')
    own,seed,leader,seq=actual_schedule()
    plans=original()
    require(fingerprint(own[5][1])==fingerprint(plans[5][1])==t['data'],'shared B6 schedule')
    rows=[json.loads(line) for line in tape.splitlines()]
    api=dict(GROUP=4,CourseRide=course.CourseRide,group_wave=train.group_wave,patch=patch,BANDS=curriculum.BANDS,defaultdict=collections.defaultdict,
             course=course,service_example=service_example,next_size=curriculum.next_size,EXPANSION=curriculum.EXPANSION)
    history112.extract(e(104)/'paired.py',['collect_wave','decide','pools_for'],api)
    levels={};knobs={}
    actions,size=api['decide'](own[5][1],rows,levels,1)
    target=api['pools_for'](teach(),size,levels,7)
    a2,n=advance(own[5][1],rows,knobs,100,1)
    require(actions==a2 and n==size,'decision audit')
    rebuilt=adaptive(teach(),knobs,n,2)
    canonical=lambda x:[[course.navigation_task(r) for r in band] for band in x]
    require(canonical(rebuilt)==canonical(target),'physical inputs')
    fields=collections.Counter()
    for band1,band2 in zip(rebuilt,target,strict=True):
        for r,v in zip(band1,band2,strict=True):
            fields.update([k for k in r.keys()|v.keys() if r.get(k)!=v.get(k)])
    save(home()/'physical.json',dict(archive_schema=fingerprint(rebuilt),E104_schema=fingerprint(target),
        canonical=fingerprint(canonical(target)),fields=fields,decisions=len(actions),size=n))
    target=rebuilt
    q=read(e(104)/'registration.json')
    require(q['rides'][6]==4000 and q['seed_by_block'][6]==plans[6][0]==own[6][0]==101972 and q['group']==4,'fair quota')
    control=read(destination()/'plans.json')['plans']['7']
    require(control['archive']==fingerprint(plans[6][1]) and control['actual']==fingerprint(own[6][1]),'controls')
    pools=dict(teacher=own[6][1],frozen=plans[6][1],self=target)
    decisions=dict(teacher=seq[6],frozen=plans[5][2],self=actions)
    files=[Path(__file__),X/'validate_groups112.py',X/'pools112.py',X/'early112.py',X/'trace112.py',e(104)/'paired.py',e(104)/'registration.json',
           check,destination()/'plans.json',U/'registration.json',A/'seal.json',e(101)/'alternatives.py']
    spec=dict(scope='B07 only, actual verified common B06. Independent of primary. No use in winner training.',start=r,seed=101972,groups=1000,
        episodes=4000,block_target=8192,wave=1024,strict=profile(torch),pools={k:fingerprint(p) for k,p in pools.items()},
        observe='B07',reuse='only exact matched 4000 episodes from equal parents; compare all groups after join',changes=decisions)
    key=pin(home(),spec,files+[home()/'physical.json'])
    return key,m,st,pools,api
def repeat(key,start,st,pools,api,k):
    folder=home()/k;model=train.model('grpo')
    apply(model,st)
    p=pools[k];deck=course.CourseDeck(p[0],p[1],101972,p[2])
    deck.weak.update({name:val for name,val in st['queue']['weak'].items() if name in deck.by_name})
    ident=dict(registration=key,branch=k,parent=start['semantic'],budget=8192,unit='commands',start=st['counters'],
               seed=101972,data=fingerprint(p),initdeck=fingerprint(queue_of(deck)),current=[],width=4,quota=4000)
    save(folder/'contract.json',ident)
    previous=load(folder,ident,False)
    if not previous:
        waves=[];allrows=[];used=0;model.net.train()
        while deck.i<1000:
            require_strict(torch)
            rec=api['collect_wave'](model,deck,min(1024,8192-used) if used<8192 else 1024,1000-deck.i)
            allrows.extend(rec);used+=sum(r['steps'] for r in rec)
            deck.observe(rec,'B07/'+str(used))
            waves.append(dict(local=used,commands=model.commands,updates=model.updates,loss=model.last_loss,
                             state=fingerprint(capture(model)),draw=fingerprint(queue_of(deck)),rides=sha(pack(rec))))
            if len(waves)%25==1:print(utc(),k,len(waves),deck.i,used,flush=True)
        require(len(allrows)==4000 and deck.i==1000 and model.commands-st['counters']['commands']==used,'quota')
        state=train.snapshot_state(model,deck,waves)
        data=dict(observed=sorted({r['name'] for r in allrows}),coverage=len({r['name'] for r in allrows}&set(deck.by_name)),size=len(p[0]))
        publish(folder,ident,state,tape_text(allrows),data)
        previous=load(folder,ident)
    m,z,tape,detail=previous
    rows=[json.loads(l) for l in tape.splitlines()]
    require(len(rows)==4000 and len(z['history']) and m['parts']['queue']==fingerprint(z['queue']),'matched')
    return rows,state_fields(z),z['queue']['retries']
def join(key,start,st,pools,api):
    ra=read(tracked()/'B07.json')
    t,r=contract_of(U,'A','B07','commands',8192)
    require(t['parent']==start['semantic'] and ra['paired'] and ra['proof']==r,'teacher B7')
    meta,ss,log,_=load(U/'A/B07',t);require(receipt(meta)==r,'receipt')
    old=V/'A/scratch/b07';ref=read(old/'train-result.json')
    require(digest(old/'train.jsonl')==ref['tape_sha256'],'fixed')
    archive=lines(old/'train.jsonl');last=lines(old/'waves.jsonl')[-1]
    require(len(archive)==4000 and all(read(tracked()/'B06.json')['strict_state'].values()),'reference quota')
    rows=dict(frozen=archive,teacher=[json.loads(j) for j in log.splitlines()])
    states=dict(frozen={k:last[k] for k in state_fields(ss)},teacher=state_fields(ss))
    reps=dict(frozen=read(old/'retry.json'),teacher=ss['queue']['retries'])
    for k in ('self','teacher'):
        if k not in rows or len(rows[k])!=4000:rows[k],states[k],reps[k]=repeat(key,start,st,pools,api,k)
    def matched(x):
        return sorted(x,key=lambda t:(t['grpo_group'],t['grpo_member']))
    result={}
    for k in rows:
        s=true_stats(rows[k]);require(s['episodes']==4000 and s['commands']==states[k]['commands']-st['counters']['commands'],'actual')
        result[k]=dict(data=fingerprint(pools[k]),assignments=[len(z) for z in pools[k]],outcomes=s,tape=sha(pack(rows[k])),
                       state=states[k],steps=states[k]['updates']-st['counters']['updates'],retries=len(reps[k]))
        print(k,s['commands'],s['wins'],s['varied'],result[k]['steps'],flush=True)
    pair={}
    for a,b in itertools.combinations(rows,2):
        x,y=matched(rows[a]),matched(rows[b])
        pair[a+'-'+b]=dict(first_issue=discrepancy(x,y),first_end=discrepancy(rows[a],rows[b]),common_tasks=sum(r['name']==s['name'] for r,s in zip(x,y)),
          equal_commands=sum(r['commands']==s['commands'] for r,s in zip(x,y)),equal={k:states[a][k]==states[b][k] for k in states[a]})
    save(home()/'verified.json',dict(registration=key,outputs=result,pairs=pair))
if __name__=='__main__':
    args=common()
    if sys.argv[1]=='run':repeat(*args,'self')
    elif sys.argv[1]=='compare':join(*args)
    else:require(sys.argv[1]=='check','operation');print(name(home()))
