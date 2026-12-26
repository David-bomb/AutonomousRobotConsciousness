"""Исполнить остальные легальные действия в тех же 1 605 состояниях разногласия."""
import os
from sensor_causal import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',default='causal1');p.add_argument('--output',default='causal_all');p.add_argument('--model',default='round2.pt');p.add_argument('--reverse',action='store_true');p.add_argument('--after',default=0,type=int);a=p.parse_args();folder=HERE/a.folder;dst=HERE/a.output;dst.mkdir(exist_ok=True);bank={r['name']:r for r in rows('train')+rows('aux')};registration=json.loads((folder/'bank.json').read_bytes());assert file_hash(HERE/a.model)==registration['parent'];write(dst/'bank.json',dict(**registration,source=a.folder,source_register=file_hash(folder/'bank.json')));initialize(a.model)
    added=0;rescued=0
    portion=registration['maps'][a.after:]
    for idx,(name,geometry) in enumerate(reversed(portion) if a.reverse else portion,1):
        target=dst/(name+'.npz');source=folder/(name+'.npz')
        if target.exists():continue
        with np.load(source) as src:data=dict(src)
        assert str(data['geometry'])==geometry
        if 'meta' in data:
            r=bank[name];env=Environment(student.level(r),health_period=2);prev=(None,None);cache={};locations={int(meta[0]):j for j,meta in enumerate(data['meta'])}; tails=json.loads(str(data['actions']));mix=float(data['policy'])
            for step,command in enumerate(str(data['trace'])):
                v=env.view
                if step in locations:
                    j=locations[step];rewards=data['rewards'][j];beforewin=(rewards[:,0]>0).any()
                    for act in np.where(data['legal'][j]&(rewards[:,0]<0))[0]:
                        sim=snapshot(env);sim.step(MOVES[act]);rest,_=traverse(sim,(v.fuel_distance,v.repair_distance),cache,mix,False);tails[j].append(str(act)+rest);added+=1
                        rewards[act]=[int(cp.complete(sim.view.memory) or sim.status is Status.SUCCESS),int(sim.refuels>0),int(sim.repairs>0),min(200,sim.fuel+sim.health)]
                    rescued+=int(not beforewin and (rewards[:,0]>0).any())
                    assert (rewards[data['legal'][j],0]>=0).all()
                prev=v.fuel_distance,v.repair_distance;env.step(MOVES[int(command)])
            data['actions']=json.dumps(tails)
        if not target.exists():
            tmp=target.with_suffix(f'.{os.getpid()}.tmp.npz')
            np.savez_compressed(tmp,**data)
            if a.reverse and target.exists():
                tmp.unlink()
            else:
                tmp.replace(target)
        if idx%100==0:print('maps',idx,'additional continuations',added,'newly salvageable',rescued,flush=True)
    print('complete',added,rescued,flush=True)
if __name__=='__main__':main()
