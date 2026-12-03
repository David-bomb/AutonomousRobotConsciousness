"""Independently execute all distinct recorded controls and calculate matched causal deltas."""
import argparse,json
from collections import Counter
from hashlib import sha256
from banks import HERE,bank,save
from common import env,MOVES,Status

def audit(name):
    path=HERE/(name+'.jsonl');src=list(map(json.loads,path.read_bytes().splitlines()));catalog={};counts=Counter();out={};examples=[]
    for row in src:
        if row['split'] not in catalog:catalog[row['split']]=bank(row['split'])
        r=catalog[row['split']][row['index']];assert r['geometry']==row['geometry'];head=bytes.fromhex(row['prefix']);runs=row['runs'];base=runs['parent']['outcome']=='SUCCESS'
        unique={}
        for key,run in runs.items():
            tail=bytes.fromhex(run['actions']);changed=run.get('edits',[]);first=changed[0][0] if changed else -1
            unique.setdefault(tail,[]).append((key,run,first))
        for tail,arms in unique.items():
            e=env(r);sequence=head+tail;requested={first for _,_,first in arms if first>=0};first_state={};
            for a in sequence:
                assert e.status is Status.RUNNING
                if e.steps in requested:
                    v=e.view;first_state[e.steps]=dict(step=e.steps,refuels=e.refuels,repairs=e.repairs,stock=[e.fuel,e.health],sensor=[v.fuel_distance,v.repair_distance],position=list(v.position),goal_delta=[v.dx,v.dy])
                e.step(MOVES[a])
            assert e.status is not Status.RUNNING;counts.update(unique_trajectories=1,physical_actions=len(sequence))
            for key,run,first in arms:
                assert e.status.name==run['outcome']
                for field in ('steps','fuel','health','refuels','repairs'):
                    if field in run:assert getattr(e,field)==run[field],(key,field)
                ok=e.status.name=='SUCCESS';c=out.setdefault(key,Counter());c.update(n=1,success=int(ok),rescued=int(ok and not base),lost=int(base and not ok),edited=int(first>=0),swaps=len(run.get('edits',[])))
                state=first_state.get(first)
                if state and not (state['refuels'] and state['repairs']):c.update(first_edit_before_both_visits=1)
                if key!='parent' and ok!=base:
                    change=run.get('edits',[]);moves=[MOVES[i].name for i in change[0][1:]] if change else []
                    examples.append(dict(geometry=r['geometry'],name=r['name'],group=row['group'],step=row['step'],policy=key,status=e.status.name,parent=runs['parent']['outcome'],steps=e.steps,parent_steps=len(head)+len(bytes.fromhex(runs['parent']['actions'])),first_edit=state,first_moves=moves,changes=len(change),trajectory_sha=sha256(sequence).hexdigest()))
    obj=dict(source=path.name,sha256=sha256(path.read_bytes()).hexdigest(),roots=len(src),counts=counts,outcomes=out,exceptions=examples)
    save(HERE/(name+'.audit.json'),obj);print(name,len(src),dict(counts),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('batches',nargs='+')
    for name in p.parse_args().batches:audit(name)
