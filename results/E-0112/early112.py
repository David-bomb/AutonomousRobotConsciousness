"""Route to B12. No legacy CLI, validation, stored parent weights or old examples."""
from pools112 import *
import time,copy,functools,traceback
from alternatives import PolicyLearner,group_wave
from series import Deck
from unittest.mock import patch
ROOT=X/'early'
STAGES=['S1','S2','S3','S4','U80']+[f'Lambda{i}' for i in range(1,7)]+[f'{s}{i}' for s in ('low','normal') for i in range(1,6)]+['elect']+['adapt'+str(i) for i in range(1,8)]+['B00']+[f'B{i:02}' for i in range(1,13)]
def registration():
    archive=verify_archive()
    reg=read(X/'dependencies.json')
    regs=reg['teacher']
    late=[dict(sizes={str(a):b for a,b in zip((1,2,3),n)},tier=t) for n,t in
          [((16,80,16),2),((32,160,16),2),((32,160,16),3),((32,160,16),3),((32,160,16),3),((80,160,32),3)]]
    for j,item in enumerate(late,6):
        p=e(100)/('block-%03d'%(j-5))
        require(all(read(p/'plan.json')[k]==v for k,v in item.items()),'stages')
    files=raw_inputs()+[X/'dependencies.json',X/'checks/schedule-history.json',A/'seal.json']
    for p in raw_inputs():
        require(archive[name(p)]['sha256']==digest(p),'input '+name(p))
    src=[X/k for k in ('scope112.py','engine112.py','pools112.py','early112.py','drive112.py')]
    for j in (94,95,96,97,98,99,100,101,102,105,106):
        src+=list(e(j).glob('*.py'))
    src+=list((D/'maze').glob('*.py'))+[e(18)/'policy.py',e(18)/'audit/audit_splits.py']
    for p in src:
        if not p.is_relative_to(X):require(name(p) in archive and archive[name(p)]['sha256']==digest(p),name(p))
    early=dict(roots=['random 95002','same seed 95002 fresh for each B00'],comparison='A vs B with process restart B after first block',seed=95002,
        units='commands plus complete collection and coverage',base=[dict(v['sampler'],budget=v['budget'],seed=v['seed']) for v in regs[:5]],
        trace=late,sarsa=dict(lr=.0003,batch=48,epsilon=[.5,.1]),trace_cfg=dict(lr=.0003,batch=48,epsilon=[.15,.15],gamma=.9,trace=.85),
        grpo=dict(group=4,T=.25,epochs=2,clip=[.8,1.2],budget=8192,lr=.0001,normal=.0003,low=.0001),
        teacher='5+5, choose by dev wins, lower collisions, normal if exact tie; then 6 adaptive and 1 common, resume own optimizer',
        main='5 low plus 7 generated teacher plans, fresh independent model, empty Adam. Current physical reward. Fixed historical stage advancement.',
        ordering=STAGES,limits='No historical evaluation. No other seed selection. Two separate processes. Stop on first unequal semantic receipt.',
        environment=profile(torch),data=seal_code(files),code=seal_code(src))
    require(early['environment']==read(e(105)/'registration.json')['device'],'CUDA environment changed')
    print('pinned',save(ROOT/'registration.json',early))
def model(method,lr=.0001,trace=False):
    if method=='grpo':return PolicyLearner(dict(method='grpo',lr=lr,batch=48,epsilon=[.15,.15]))
    return (open_stage.TraceLearner if trace else learning.Learner)(dict(method='sarsa',lr=.0003,batch=48,epsilon=[.15,.15] if trace else [.5,.1]))
def action_dev(net,folder):
    rows=course.assess_rows('dev');net.eval(); records=[]
    with torch.inference_mode():
        for i in range(0,len(rows),32):
            active=[course.CourseRide(r) for r in rows[i:i+32]]
            cache={}
            while active:
                views=[r.view() for r in active]
                new=list(dict.fromkeys(v for v in views if v not in cache))
                if new:cache.update(zip(new,net(*batch([observation(v) for v in new],'cuda')).argmax(1).tolist()))
                ongoing=[]
                for ride,v in zip(active,views):
                    if ride.step(cache[v])[1]:records.append(ride.record())
                    else:ongoing.append(ride)
                active=ongoing
    require(len(records)==len({r['name'] for r in records})==100,'dev count')
    stats=dict(wins=sum(r['success'] for r in records),steps=sum(r['steps'] for r in records),bumps=sum(r['bumps'] for r in records),
               weights=net_digest(net),tape=save(folder/'dev.json',records))
    save(folder/'score.json',stats)
    return stats
def wait_peer(root,label,tag,value):
    a=root/'sync'/label/(tag+'.json');b=root/'sync'/('B' if label=='A' else 'A')/(tag+'.json')
    save(a,value)
    while not b.exists():
        if (root/'STOP').exists():raise RuntimeError('peer stopped')
        time.sleep(.5)
    peer=read(b)
    if peer!=value:
        save(root/label/'divergence.json',dict(stage=tag,own=value,peer=peer))
        raise ValueError('first mismatch '+tag)
def snapshot_state(learner,deck,waves):
    return dict(capture(learner),queue=queue_of(deck),history=waves)
def train(tag,learner,deck,reward,budget,root,ab,registration,parent,pools,seed,kind,own=None):
    """Only accepted block boundaries may be restored. No speculative state application."""
    pair=root.parent;dest=root/tag
    ids=sorted(r['name'] for r in pools[0]);require(len(ids)==len(set(ids)) and all('train' in r['name'] for p in pools for r in p),'coverage')
    start=capture(learner)
    ident=dict(registration=registration,branch=tag,parent=parent,seed=seed,kind=kind,unit='commands',budget=budget,
        start=start['counters'],initial=fingerprint(start),data=fingerprint(pools),initdeck=fingerprint(queue_of(deck)),current=ids,
        width=4 if kind=='grpo' else 1,reward=reward)
    save(dest/'contract.json',ident)
    previous=load(dest,ident,False)
    if previous:
        meta,state,raw,extra=previous
        apply(learner,state)
        weak=state['queue']['weak']
    else:
        learner.net.train(); used=0;covered=set();rows=[];waves=[];start_time=time.monotonic()
        initial_grad=[];orig=learner.grad
        def step():
            before=fingerprint({k:t.grad for k,t in learner.net.named_parameters()})
            orig()
            require(all(x['exp_avg'].is_cuda and x['exp_avg_sq'].is_cuda for x in learner.optim.state.values()),'Adam CPU')
            initial_grad.append(dict(grad=before,adam=fingerprint(learner.optim.state_dict()),net=net_digest(learner.net)))
            del learner.grad
        learner.grad=step
        while used<budget or not set(ids)<=covered:
            require_strict(torch)
            wanted=min(1024,budget-used) if used<budget else 1024
            if kind=='grpo':
                rides=group_wave(learner,deck,wanted,course.CourseRide)
                require(len(rides)%4==0,'group shape')
            elif kind in ('u80','lambda'):
                with patch.object(course.trainer,'OpenRide',open_stage.RewardRide):
                    rides=course.trainer.wave_train(learner,deck,wanted,course.previous.NAME)
            else:rides=course.trainer.wave_train(learner,deck,wanted,'excess-v1')
            covered.update(r['name'] for r in rides); used+=sum(r['steps'] for r in rides)
            if kind=='lambda':deck.observe(rides,f"block-{int(tag[6:]):03}-{used}")
            if kind=='grpo':deck.observe(rides,f"{tag}/{used}")
            rows.extend(rides)
            waves.append(dict(local=used,commands=learner.commands,updates=learner.updates,loss=learner.last_loss,
                          state=fingerprint(capture(learner)),draw=fingerprint(queue_of(deck)),rides=sha(pack(rides))))
            if len(waves)==1 or len(waves)%100==0:print(utc(),ab,tag,len(waves),used,'seen',len(covered),'of',len(ids),'sec',round(time.monotonic()-start_time,1),flush=True)
        require(len(initial_grad)==1,'first update')
        raw=b''.join(pack(r)+b'\n' for r in rows)
        state=snapshot_state(learner,deck,waves)
        extra=dict(first=initial_grad[0],wins=sum(r['success'] for r in rows),episodes=len(rows),
             first_maps=[r['name'] for r in rows[:8]],drawn=deck.i,commands=used,updates=learner.updates-start['counters']['updates'],
             nonconstant=0,retries=len(state['queue']['retries']))
        if kind=='grpo':
            scores=collections.defaultdict(set)
            for r in rows:scores[r['grpo_group']].add(r['actual_return'])
            extra['nonconstant']=sum(len(s)>1 for s in scores.values())
        meta=publish(dest,ident,state,raw,extra)
        weak=state['queue']['weak']
        print(utc(),ab,'sealed',tag,extra['commands'],extra['updates'],extra['wins'],meta['weights'][:12],flush=True)
    require(fingerprint(queue_of(deck))==ident['initdeck'] if previous else True,'fresh deck')
    wait_peer(pair,ab,tag,dict(key=meta['semantic'],weights=meta['weights'],parts=meta['parts'],tape=meta['tape'],extra=meta['extra']))
    return meta['semantic'],weak,raw,state
def run(label,cut):
    setup()
    plan=read(ROOT/'registration.json');reg=digest(ROOT/'registration.json');root=ROOT/label
    require(profile(torch)==plan['environment'],'environment')
    for f,h in (plan['code']|plan['data']).items():require(digest(D/f)==h,'registration mismatch '+f)
    opened=fresh_only(root,raw_inputs()+[ROOT/'STOP']+[ROOT/'sync'/a/(tag+'.json') for a in ('A','B') for tag in STAGES])
    q=lambda tag,value:wait_peer(ROOT,label,tag,value)
    runner=functools.partial(train,root=root,ab=label,registration=reg)
    print(utc(),label,'ready',os.getpid(),flush=True)
    seed=plan['seed'];base=model('sarsa');parent='RANDOM';s96=lines(e(96)/'train.jsonl')
    first=[r for r in s96 if r['tier']==1][:16];second=[r for r in s96 if r['tier']==2]
    require(second==read(e(99)/'train.json')[:80],'uniform')
    for i,(tag,n) in enumerate(zip(STAGES[:5],(16,16,32,80,80))):
        chosen=(first if i==0 else second)[:n];prior=first if i>0 else []
        r=plan['base'][i];s=r['seed']
        require(course.trainer.training_plan(chosen,prior,'x',0,seed,s)['rows_sha256']==r['rows_sha256'],'rows '+tag)
        deck=Deck(chosen,prior,s,False)
        parent,_,_,state=runner(tag,base,deck,'excess-v1' if i<4 else 'log-linear-exp',65536,
             parent=parent,pools=[chosen,prior,[]],seed=s,kind='sarsa' if i<4 else 'u80')
        if cut and i==0:
            save(root/'planned-cut.json',dict(utc=utc(),pid=os.getpid(),tag=tag,parent=parent));return 42
    pools=read(e(100)/'training-bank.json');pools={t:[r for r in pools if r['tier']==t] for t in (1,2,3)}
    base=model('sarsa',trace=True);apply(base,state);weak={}
    for i,d in enumerate(plan['trace'],1):
        if i==3:weak={}
        deck,_=open_stage.block_plan(pools,{int(k):v for k,v in d['sizes'].items()},d['tier'],i,weak,base.commands,base.updates)
        parent,weak,_,state=runner(f'Lambda{i}',base,deck,'log-linear-exp',8192,parent=parent,
            pools=[deck.current,deck.prior,[]],seed=100200+i,kind='lambda')
    sar=parent; sar_state=state
    low=low_pools();candidates={};scores={}
    for name_,lr in [('low',.0001),('normal',.0003)]:
        base=model('grpo',lr);apply(base,sar_state,True)
        parent=sar;weak={}
        for i,(s,p) in enumerate(low,1):
            deck=course.CourseDeck(p[0],p[1],s,p[2]);deck.weak.update({k:v for k,v in weak.items() if k in deck.by_name})
            tag=name_+str(i)
            parent,weak,_,state=runner(tag,base,deck,'log-linear-exp',8192,parent=parent,pools=p,seed=s,kind='grpo')
        candidates[name_]=(parent,state)
        scores[name_]=action_dev(base.net,root/tag)
    chosen=min(('normal','low'),key=lambda a:(-scores[a]['wins'],scores[a]['bumps']/scores[a]['steps']))
    q('elect',dict(scores=scores,chosen=chosen))
    save(root/'teacher.json',dict(scores=scores,chosen=chosen))
    parent,state=candidates[chosen]
    base=model('grpo');apply(base,state)
    for group in base.optim.param_groups:group['lr']=.0001
    bank=teach();levels={};size=100;blocks=list(low);weak={}
    for j in range(1,8):
        s=101970+j;p=adaptive(bank,levels,size,j)
        blocks.append((s,p))
        deck=course.CourseDeck(p[0],p[1],s,p[2]);deck.weak.update({k:v for k,v in weak.items() if k in deck.by_name})
        tag='adapt'+str(j)
        parent,weak,tape,_=runner(tag,base,deck,'log-linear-exp',8192,parent=parent,pools=p,seed=s,kind='grpo')
        decisions,size=advance(p,[json.loads(r) for r in tape.splitlines()],levels,size,j)
        save(root/tag/'decisions.json',dict(decisions=decisions,size=size))
    course_hash=save(root/'pools.json',blocks)
    setup(seed);base=model('grpo')
    require(not base.optim.state and base.commands==base.updates==0,'fresh B00')
    info=dict(fresh=fingerprint(capture(base)),weights=net_digest(base.net),schedule=course_hash,teacher=parent)
    q('B00',info);save(root/'B00.json',info)
    parent=sha(pack(info));weak={}
    for i,(s,p) in enumerate(blocks,1):
        if i==6:weak={}
        deck=course.CourseDeck(p[0],p[1],s,p[2]);deck.weak.update({k:v for k,v in weak.items() if k in deck.by_name})
        parent,weak,_,state=runner(f'B{i:02}',base,deck,'log-linear-exp',8192,parent=parent,pools=p,seed=s,kind='grpo')
    dev=action_dev(base.net,root/'B12')
    save(root/'done.json',dict(semantic=parent,dev=dev,inputs=sorted(n for n in opened if not n.startswith(name(X)+'/')),registration=reg))
    print(utc(),label,'B12',dev,flush=True)
    return 0
if __name__=='__main__':
    if sys.argv[1]=='register':setup();registration()
    else:sys.exit(run(sys.argv[1],'cut' in sys.argv))
