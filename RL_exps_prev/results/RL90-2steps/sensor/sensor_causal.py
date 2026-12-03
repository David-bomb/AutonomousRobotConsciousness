"""Сбор контрфактических поездок на расхождениях двух обученных ранних политик."""
from sensor_train import *
from sensor_policy import Hybrid,RETRAINED,seen_services
from copy import copy

def initialize(model,historical_unmasked=False):
    global CTRL,SECOND,EARLY,HISTORICAL_UNMASKED
    HISTORICAL_UNMASKED=historical_unmasked
    torch.set_num_threads(1);CTRL=cp.load(INCUMBENT.read_bytes());SECOND=cp.load(RETRAINED.read_bytes());EARLY=Early(HERE/model)

def snapshot(env):
    sub=copy(env);sub._memory=copy(env._memory);return sub

def traverse(env,prev,cache,mode,record=False):
    trace=[];states=[]
    while env.status is Status.RUNNING and not cp.complete(env.view.memory):
        v=env.view;key=v,prev
        if key not in cache:
            qa=Hybrid.reference(CTRL,v,prev);qb=Hybrid.reference(SECOND,v,prev);cache[key]=(qa,qb)
        qa,qb=cache[key];votes=(1-mode)*qa+mode*qb
        if record and qa.argmax()!=qb.argmax():states.append((snapshot(env),prev))
        act=int(votes.argmax());trace.append(str(act));prev=v.fuel_distance,v.repair_distance;env.step(MOVES[act]);assert env.moved
    return ''.join(trace),states

def sample(job):
    r,folder,index=job;path=folder/(r['name']+'.npz')
    if path.exists(): return
    env=Environment(student.level(r),health_period=2); cache={};rng=np.random.default_rng(int(r['geometry'][:14],16)); policy=float(rng.choice([0,.25,.5,.75,1.])); trace,states=traverse(env,(None,None),cache,policy,True)
    actions=[];outcomes=[];events=[]
    if states:
        priority=np.array([int(min(s.fuel-s.view.fuel_distance,2*s.health-s.view.repair_distance)<8) for s,_ in states]); val=rng.random(len(states))+.35*priority;val[0]+=.65
        selected=sorted(np.argsort(val)[-min(7,len(states)):]);teacher=tutor.Teacher(env.level)
        for j in selected:
            before,pair=states[j]; v=before.view;qa,qb=cache[(v,pair)];parts=EARLY.parts(v,pair);base,scores,gradient,legal,prob=parts
            extra=int(base.argmax()) if HISTORICAL_UNMASKED else int(np.where(legal,base,-np.inf).argmax())
            choices=np.unique([qa.argmax(),qb.argmax(),((qa+qb)/2).argmax(),extra]); rewards=np.full((8,4),-1,'i2');tails=[]
            for a in choices:
                sim=snapshot(before);sim.step(MOVES[a]);assert sim.moved or HISTORICAL_UNMASKED
                t,_=traverse(sim,(v.fuel_distance,v.repair_distance),cache,policy,False);tails.append(str(a)+t)
                final=sim.status.name; done=cp.complete(sim.view.memory);rewards[a]=[int(done or final=='SUCCESS'),int(sim.refuels>0),int(sim.repairs>0),min(200,sim.fuel+sim.health)]
            x,_=features(v,pair);z=pack_inputs(x,qa,qb,parts)
            events.append((z.astype('f2'),legal,teacher.scores(before),teacher.gradients(before),rewards,np.asarray([before.steps,qa.argmax(),qb.argmax(),extra],np.int16)))
            actions.append(tails);outcomes.append([v.position,v.fuel,v.health,pair])
    data=dict(name=r['name'],geometry=r['geometry'],trace=trace,policy=policy,outcome=env.status.name,complete=cp.complete(env.view.memory),actions=json.dumps(actions),visits=json.dumps(outcomes))
    if events:data.update(dict(zip(('x','legal','q','sign','rewards','meta'),map(np.stack,zip(*events)))))
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**data);tmp.replace(path)

def pack_inputs(x,qa,qb,parts):
    _,rel,grad,legal,p=parts
    return np.column_stack([x,np.maximum(qa,-5),np.maximum(qb,-5),rel,grad,p,qa==qa.max(),qb==qb.max()]).astype('f4')

def main():
    p=argparse.ArgumentParser();p.add_argument('--maps',type=int,default=800);p.add_argument('--model',default='round2.pt');p.add_argument('--output',default='causal1');p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=912876);p.add_argument('--historical-unmasked',action='store_true');args=p.parse_args();rng=np.random.default_rng(args.seed)
    excluded=set()
    for name in ('select1','terminal1'):
        excluded.update(g for _,g in json.loads((HERE/name/'bank.json').read_bytes())['maps'])
    bank=[]
    for name in ('train','aux'):
        for t in range(1,5):
            group=[r for r in rows(name) if r['tier']==f'H{t}' and r['geometry'] not in excluded];rng.shuffle(group);bank+=group[:args.maps//8]
    rng.shuffle(bank);assert len(bank)==len({r['geometry'] for r in bank})==args.maps
    folder=HERE/args.output;folder.mkdir(exist_ok=True);write(folder/'bank.json',dict(seed=args.seed,maps=[(r['name'],r['geometry']) for r in bank],parent=file_hash(HERE/args.model),early=[file_hash(p) for p in (INCUMBENT,RETRAINED)]))
    with ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(args.model,args.historical_unmasked)) as pool:
        for n,_ in enumerate(pool.map(sample,[(r,folder,i) for i,r in enumerate(bank)]),1):
            if n%50==0: print('causal maps',n,flush=True)
if __name__=='__main__': main()
