"""Independent data source only. PPO does not initialize B00."""
from early112 import *
import early112 as original
PPO=X/'ppo'
TAGS=[f'{p}{i}' for p in ('low','normal') for i in range(1,6)]+['elect']+['fam'+str(j) for j in range(1,5)]
def teacher():
    bank=teach();prior=[]
    for i,(n,r) in enumerate(((100,3),(200,7),(500,14),(1000,20)),1):
        a=bank[:n];s=101801+i
        near=[v for x in a if (v:=moved(x,s,r))]
        serv=[w for j,row in enumerate(a[:200]) if (w:=service_example(row,('F','R')[(j//10+j%10)%2],s))] if i in (2,4) else []
        yield s,([a,prior,near+serv] if i==4 else [near+serv,a if i>=2 else [],[]])
        prior=near[:100]+serv[:100]
def archive_check():
    res={}
    for prefix,schedule in [('ppo-mixed-normal',low_pools()),('ppo-mixed-low',low_pools()),('ppo-families',teacher())]:
        for i,(s,p) in enumerate(schedule,1):
            folder=next((e(101)/prefix).glob('b%03d*'%i))
            plan=read(folder/'plan.json')
            require(plan['method']=='ppo' and plan['seed']==s and plan['budget']==8192,'plan')
            for k,sub in zip(('current','review','short'),p):require(plan[k]==[v['name'] for v in sub],k)
            require(read(folder/'short-maps.json')==p[2],'short')
            if prefix.endswith('families'):require(read(folder/'current-maps.json')==p[0],prefix)
            res[prefix+str(i)]=fingerprint(p)
    print('ppo schedules',save(X/'checks/ppo-pools.json',res))
def sar_guard(label):
    prev='RANDOM'
    for k in STAGES[:11]:
        source=ROOT/label/k;ident=read(source/'contract.json')
        require(ident['registration']==digest(ROOT/'registration.json') and ident['parent']==prev and ident['branch']==k,'early')
        row=load(source,ident)
        prev=row[0]['semantic']
        for who in ('A','B'):require(read(ROOT/'sync'/who/(k+'.json'))['key']==prev,'pair')
    return prev,row[1]
def register():
    setup()
    parents=[sar_guard(z)[0] for z in ('A','B')];require(parents[0]==parents[1],'unpaired')
    spec=dict(seed=95002,archive=digest(A/'seal.json'),extra=digest(X/'archive-sources/seal.json'),device=profile(torch),
        init='own early Lambda6 weights only',parent=parents[0],batch=48,method='ppo',temperature=.25,gamma=.97,epochs=3,
        mixed_lr=[.0001,.0003],family_lr=.0001,budget=8192,plus='complete final wave and coverage',
        protocol='elect higher dev successes then lower bumps then normal, continue state, fixed B004 as donor',
        code=seal_code([Path(__file__),X/'early112.py',X/'pools112.py',X/'engine112.py',e(101)/'alternatives.py']),
        inputs=seal_code(raw_inputs()+[X/'checks/ppo-pools.json']),tags=TAGS)
    print('ppo registration',save(PPO/'registration.json',spec))
def run_ppo(label):
    setup()
    plan=read(PPO/'registration.json');root=PPO/label;reg=digest(PPO/'registration.json')
    for f,h in (plan['code']|plan['inputs']).items():require(digest(D/f)==h,f)
    sar,state0=sar_guard(label)
    require(sar==plan['parent'] and profile(torch)==plan['device'],'parent')
    opened=fresh_only(root,raw_inputs()+[PPO/'sync'/a/(t+'.json') for a in ('A','B') for t in TAGS])
    def step(tag,l,p,seed,parent,weak):
        deck=course.CourseDeck(p[0],p[1],seed,p[2])
        deck.weak.update({k:v for k,v in weak.items() if k in deck.by_name})
        # Same train loop with CourseRide in place of OpenRide. Observe retry outcomes after each wave.
        stock=course.trainer.wave_train
        def wave(l0,d,w,n):
            records=stock(l0,d,w,n); d.observe(records,f'{tag}/{l0.commands}')
            return records
        with patch.multiple(course.trainer,OpenRide=course.CourseRide,wave_train=wave):
            return train(tag,l,deck,'log-linear-exp',8192,root,label,reg,parent,p,seed,'ppo')
    blocks=low_pools();candidates={};scores={}
    for kind,lr in [('low',.0001),('normal',.0003)]:
        l=PolicyLearner(dict(method='ppo',lr=lr,batch=48,epsilon=[.15,.15]))
        apply(l,state0,True);parent=sar;weak={}
        for i,(s,p) in enumerate(blocks,1):
            tag=kind+str(i);parent,weak,_,st=step(tag,l,p,s,parent,weak)
        candidates[kind]=(parent,st);scores[kind]=action_dev(l.net,root/tag)
    chosen=min(('normal','low'),key=lambda a:(-scores[a]['wins'],scores[a]['bumps']/scores[a]['steps']))
    wait_peer(PPO,label,'elect',dict(scores=scores,chosen=chosen))
    parent,state=candidates[chosen]
    l=PolicyLearner(dict(method='ppo',lr=.0001,batch=48,epsilon=[.15,.15]))
    apply(l,state)
    for g in l.optim.param_groups:g['lr']=.0001
    weak={}
    for j,(s,p) in enumerate(teacher(),1):
        tag='fam'+str(j);parent,weak,_,st=step(tag,l,p,s,parent,weak)
    dev=action_dev(l.net,root/tag)
    save(root/'done.json',dict(semantic=parent,dev=dev,registration=reg,inputs=sorted(n for n in opened if not n.startswith(name(X)+'/'))))
if __name__=='__main__':
    if sys.argv[1]=='check':archive_check()
    elif sys.argv[1]=='register':register()
    else:run_ppo(sys.argv[1])
