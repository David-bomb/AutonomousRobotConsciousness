"""Физическая проверка вариантов двух ранних сетей при общем позднем продолжении."""
from sensor_hybrid import *
from sensor_council import Council,fork_mask,guard
CSPECS=[(m,0,0,0) for m in (0.,.25,.5,.75,1.)]+[(m,l,v,t) for m in (0.,.4,.7,1.) for l,v,t in ((.35,.15,.3),(.7,.35,.6),(1.25,.08,1.0))]
GUARDS=[None]*len(CSPECS)
for base in (2,9):
    for mask in ((0,0),(3,0),(7,0),(2,1),(7,1)):
        CSPECS.append(CSPECS[base]);GUARDS.append(mask)
for spec in [(0,.5,.25,2.),(0,.8,.25,3.),(.35,.6,.2,2.5),
             (0,2.5,.25,.45,1),(0,3.5,.25,.60,2),(0,4.,.3,.38,2),
             (.35,3.,.20,.5,2),(.55,3.5,.25,.55,2)]:
    CSPECS.append(spec);GUARDS.append(None)

def init_trial(path,ids,terminal):
    global CTRL,CONFIG,FULL
    torch.set_num_threads(1);CTRL=Council(HERE/path);CONFIG=ids;FULL=terminal

def evaluate_row(r):
    refs={};learned={};late={};masks={};trips=[]
    for i in CONFIG:
        par=CSPECS[i];env=Environment(student.level(r),health_period=2); prev=(None,None);actions=[];switch=None;changes=0
        while env.status is Status.RUNNING:
            v=env.view;k=v,prev
            if cp.complete(v.memory):
                if switch is None:switch=env.steps
                if not FULL:break
                if v not in late:
                    feat,legal=CTRL.a.late.directions(v);late[v]=int(np.where(legal,feat@CTRL.a.linear,-1e12).argmax())
                act=late[v]
            else:
                if k not in refs:refs[k]=CTRL.references(v,prev)
                qa,qb=refs[k]; q=(1-par[0])*qa+par[0]*qb; base=int(q.argmax())
                if par[1] and qa.argmax()!=qb.argmax():
                    if k not in learned:learned[k]=CTRL.learned(v,prev,qa,qb)
                    q=CTRL.combine(qa,qb,learned[k],par,CTRL.all_actions)
                if GUARDS[i]:
                    if k not in masks:
                        legal=np.asarray([student_move(v.window,(1,1),m) is not None for m in MOVES])
                        masks[k]=fork_mask(v,prev,legal)
                    q=guard(q,masks[k],*GUARDS[i])
                act=int(q.argmax());changes+=act!=base
            actions.append(str(act));prev=v.fuel_distance,v.repair_distance;env.step(MOVES[act]);assert env.moved
        trips.append(dict(actions=''.join(actions),status=env.status.name,switch=switch,first_f=bool(env.refuels),first_r=bool(env.repairs),both=bool(env.refuels and env.repairs),changed=changes,position=env.position,stock=[env.fuel,env.health]))
    return dict(name=r['name'],geometry=r['geometry'],tier=r['tier'],trips=trips)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--output',required=True);p.add_argument('--source',default='select1');p.add_argument('--workers',default=4,type=int);p.add_argument('--ids');p.add_argument('--terminal',action='store_true');args=p.parse_args();folder=HERE/args.output;folder.mkdir(exist_ok=True)
    ids=list(range(len(CSPECS))) if args.ids is None else list(map(int,args.ids.split(',')))
    if args.source=='dev':bank=rows('dev')
    else:
        names=[n for n,_ in json.loads((HERE/args.source/'bank.json').read_bytes())['maps']];by={r['name']:r for r in rows('train')+rows('aux')};bank=[by[n] for n in names]
    write(folder/'bank.json',dict(maps=[(r['name'],r['geometry']) for r in bank],split=args.source,ids=ids,parameters=[CSPECS[i] for i in ids],terminal=args.terminal,model=file_hash(HERE/args.model)))
    remaining=[r for r in bank if not (folder/(r['name']+'.json')).exists()]
    def save_trips(stream):
        for n,res in enumerate(stream,1):
            write(folder/(res['name']+'.json'),res)
            if n%20==0:print(n,flush=True)
    if args.workers==1:
        init_trial(args.model,ids,args.terminal);save_trips(map(evaluate_row,remaining))
    else:
        with ProcessPoolExecutor(args.workers,initializer=init_trial,initargs=(args.model,ids,args.terminal)) as pool:
            save_trips(pool.map(evaluate_row,remaining))
    batch=[json.loads((folder/(r['name']+'.json')).read_bytes())['trips'] for r in bank];scores={}
    for j,i in enumerate(ids):
        vs=[t[j] for t in batch];scores[i]=[sum(v['status']=='SUCCESS' for v in vs),sum(v['status']=='SUCCESS' or v['switch'] is not None for v in vs),sum(v['both'] for v in vs),sum(v['first_f'] for v in vs),sum(v['first_r'] for v in vs),sum(v['changed'] for v in vs)]
    def order(index):
        measured=scores[index][:3] if args.terminal else scores[index][1:3]
        return measured+[-index]
    def save_policy(index,path):
        pack=torch.load(HERE/args.model,weights_only=True)
        pack['output']=list(CSPECS[index]);pack['guard']=GUARDS[index]
        torch.save(pack,path)
        return file_hash(path)
    idx=max(ids,key=order)
    result=dict(scores=scores,chosen=idx,config=CSPECS[idx],guard=GUARDS[idx],model=save_policy(idx,folder/'winner.pt'))
    learned=[i for i in ids if CSPECS[i][1]>0]
    if learned:
        other=max(learned,key=order)
        result['best_learned']=other
        if other!=idx:result['learned_model']=save_policy(other,folder/'learned-winner.pt')
    write(folder/'summary.json',result);print(scores,idx,flush=True)
if __name__=='__main__': main()

