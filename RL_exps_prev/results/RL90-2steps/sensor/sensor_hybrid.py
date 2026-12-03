"""Настройка раннего выхода по физическим эпизодам на отдельных train-геометриях."""
from sensor_train import *
from sensor_policy import Hybrid
from functools import lru_cache
SPECS=[(1.,0,0,0,0),(1.5,0,0,0,0),(2.,0,0,0,0)]
for period in (1.,1.5,2.):
    for mode,strength,threshold,limit in [(1,1,.65,6),(1,1,.55,20),(1,.75,.4,20),(2,1,.52,100),(4,1,.9,10),(3,.3,0,0)]: SPECS.append((period,mode,strength,threshold,limit))

def initialize(model,specs,terminal):
    global NET,SCHEDULE,TERMINAL
    torch.set_num_threads(1); NET=Hybrid(HERE/model); SCHEDULE=specs; TERMINAL=terminal

def trips(r):
    cache={}; refs={}; lat={}; data=[]
    for spec in SCHEDULE:
        env=Environment(student.level(r),health_period=2); prev=(None,None); actions=[]; switch=None; changed=0
        while env.status is Status.RUNNING:
            v=env.view; k=v,prev
            if cp.complete(v.memory):
                if switch is None: switch=env.steps
                if not TERMINAL: break
                if v not in lat:
                    feats,legal=NET.anchor.late.directions(v);lat[v]=int(np.where(legal,feats@NET.anchor.linear,-1e12).argmax())
                a=lat[v]
            else:
                pk=k,spec[0]
                if pk not in refs: refs[pk]=NET.anchor_scores(v,prev,spec[0]);
                ref=refs[pk]
                if not spec[1]:a=int(ref.argmax())
                else:
                    if k not in cache: cache[k]=NET.parts(v,prev)
                    a=int(NET.hybrid_rank(v,cache[k],ref,spec).argmax());changed+=a!=int(ref.argmax())
            actions.append(str(a));prev=v.fuel_distance,v.repair_distance;env.step(MOVES[a]);assert env.moved
        data.append(dict(actions=''.join(actions),switch=switch,status=env.status.name,both=bool(env.refuels and env.repairs),first_f=bool(env.refuels),first_r=bool(env.repairs),fuel=env.fuel,health=env.health,changed=changed))
    return dict(name=r['name'],geometry=r['geometry'],tier=r['tier'],trips=data)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--output',required=True);p.add_argument('--maps',default=120,type=int);p.add_argument('--workers',default=3,type=int);p.add_argument('--source',default='select1');p.add_argument('--seed',default=449361,type=int);p.add_argument('--dev',action='store_true');p.add_argument('--terminal',action='store_true');p.add_argument('--fresh',action='store_true');p.add_argument('--ids');p.add_argument('--exclude',default='samples1,samples2,select1'); args=p.parse_args()
    if args.dev: bank=rows('dev')
    else:
        allrows=rows('train')+rows('aux');bank=[]
        if args.fresh:
            excluded=set();rng=np.random.default_rng(args.seed)
            for prefix in args.exclude.split(','):
                record=json.loads((HERE/prefix/'bank.json').read_bytes());excluded.update(g for _,g in record['maps'])
            for k in range(1,5):
                group=[r for r in allrows if r['tier']==f'H{k}' and r['geometry'] not in excluded];rng.shuffle(group);bank.extend(group[:args.maps//4]);rng.shuffle(bank)
        else:
            ids=[n for n,_ in json.loads((HERE/args.source/'bank.json').read_bytes())['maps']][:args.maps];by={r['name']:r for r in allrows};bank=[by[n] for n in ids]
    assert len(bank)==(100 if args.dev else args.maps)
    ids=[int(i) for i in args.ids.split(',')] if args.ids else list(range(len(SPECS)));specs=[SPECS[i] for i in ids];folder=HERE/args.output;folder.mkdir(exist_ok=True)
    write(folder/'bank.json',dict(seed=args.seed,split='dev' if args.dev else 'train',maps=[(r['name'],r['geometry']) for r in bank],parameters=specs,ids=ids,terminal=args.terminal,model=file_hash(HERE/args.model)))
    pending=[r for r in bank if not (folder/(r['name']+'.json')).exists()]; records=[]
    def save_trips(stream):
        for n,x in enumerate(stream,1):
            write(folder/(x['name']+'.json'),x)
            if n%20==0:print('maps',n,flush=True)
    if args.workers==1:
        initialize(args.model,specs,args.terminal);save_trips(map(trips,pending))
    else:
        with ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(args.model,specs,args.terminal)) as pool:
            save_trips(pool.map(trips,pending))
    for r in bank: records.append(json.loads((folder/(r['name']+'.json')).read_bytes()))
    scores=[]
    for i,params in enumerate(specs):
        vs=[r['trips'][i] for r in records];scores.append([sum(v['status']=='SUCCESS' for v in vs),sum(v['status']=='SUCCESS' or v['switch'] is not None for v in vs),sum(v['both'] for v in vs),sum(v['first_f'] for v in vs),sum(v['first_r'] for v in vs),sum(v['changed'] for v in vs)])
    idx=max(range(len(scores)),key=lambda j:scores[j][:3]+[-j]);weights=torch.load(HERE/args.model,weights_only=True);weights['hybrid']=list(specs[idx]);torch.save(weights,folder/'winner.pt')
    write(folder/'summary.json',dict(scores=dict(zip(ids,scores)),chosen=ids[idx],parent=file_hash(HERE/args.model),params=specs[idx]));print(scores,ids[idx],flush=True)
if __name__=='__main__':main()
