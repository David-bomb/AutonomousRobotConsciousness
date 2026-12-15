"""Выбор весов выхода по реальным независимым учебным эпизодам."""
from sensor_train import *
from sensor_policy import seen_services

STRATEGIES=[None,[1,.32,2,8,.08],[1,.08,2,25,.06],[1,.55,1.65,12,.10],[1,.22,1.3,18,.02],[1,.75,2,24,.05],[1,.45,1.5,35,.12],[1,.20,2.4,30,0],[1,.26,1,36,.05],[1,1.10,1.6,10,0]]

def run_train(r):
    import sensor_train as st
    agent=st.AGENT; cache={}; data=[]
    for params in STRATEGIES:
        env=Environment(student.level(r),health_period=2); prev=(None,None); actions=[]
        while env.status is Status.RUNNING and not cp.complete(env.view.memory) and env.steps<220:
            v=env.view;key=v,prev
            if key not in cache: cache[key]=agent.parts(v,prev)
            a=int(agent.rank(v,cache[key],params).argmax());actions.append(str(a));prev=v.fuel_distance,v.repair_distance;env.step(MOVES[a])
        data.append(dict(actions=''.join(actions),switch=cp.complete(env.view.memory),status=env.status.name,both=bool(env.refuels and env.repairs),first_f=bool(env.refuels),first_r=bool(env.repairs),fuel=env.fuel,health=env.health))
    return dict(name=r['name'],geometry=r['geometry'],tier=r['tier'],trips=data)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True);p.add_argument('--output',required=True);p.add_argument('--maps',default=144,type=int);p.add_argument('--workers',default=4,type=int);p.add_argument('--folder',default='samples1,samples2');p.add_argument('--seed',default=448261,type=int); args=p.parse_args()
    exclude=set()
    for folder in args.folder.split(','):
        manifest=json.loads((HERE/folder/'bank.json').read_bytes());exclude.update(g for _,g in manifest['maps'])
    # Independent untrained prefix set, balanced by tier.
    allrows=rows('train')+rows('aux');assert len({r['geometry'] for r in allrows})==len(allrows)
    sampled=[];rng=np.random.default_rng(args.seed)
    for k in range(1,5):
        group=[r for r in allrows if r['geometry'] not in exclude and r['tier']==f'H{k}'];rng.shuffle(group);sampled+=group[:args.maps//4]
    rng.shuffle(sampled);assert len(sampled)==args.maps;folder=HERE/args.output;folder.mkdir(exist_ok=True)
    write(folder/'bank.json',dict(seed=args.seed,maps=[(r['name'],r['geometry']) for r in sampled],parameters=STRATEGIES))
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(args.model,False)) as pool:
        records=[]
        for x in pool.map(run_train,sampled):
            records.append(x);write(folder/(x['name']+'.json'),x)
            if len(records)%20==0:print(len(records),flush=True)
    scores=[]
    for i,params in enumerate(STRATEGIES):
        values=[r['trips'][i] for r in records];scores.append([sum(v['status']=='SUCCESS' or v['switch'] for v in values),sum(v['both'] for v in values),sum(v['first_f'] for v in values),sum(v['first_r'] for v in values)])
    idx=max(range(len(scores)),key=lambda j:scores[j]+[-j]);weights=torch.load(HERE/args.model,weights_only=True);weights['strategy']=STRATEGIES[idx];torch.save(weights,folder/'winner.pt')
    write(folder/'summary.json',dict(scores=scores,chosen=idx,parent=file_hash(HERE/args.model),params=STRATEGIES[idx]));print(scores,idx,flush=True)
