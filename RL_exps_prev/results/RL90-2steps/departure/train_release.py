"""Repeat the selector of the fuel-exact release directly with the two frozen public scorers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from baseline import HERE,environment,rows,MOVES,Status
from replay_frozen import backup
from release_phase import fields as phase_fields
from departure_v2 import _native,observed_pair

def reserve_fields(v):
    x,y=v.position;w=len(v.memory[0]);h=len(v.memory);pos=y*w+x
    fields=np.zeros((8,14));state=np.zeros(4,np.int32)
    _native(''.join(v.memory).encode('ascii'),w,h,pos,pos+v.dx+w*v.dy,v.fuel,v.health,fields,state)
    return fields,tuple(map(int,state))

def population(stage,initial):
    choices=[]
    if stage=='reserve':
        for j,(safe,risk) in enumerate(((2,5),(1,5),(3,5),(4,5),(2,6),(2,8),(2,11),(2,12),(2,13),(3,9))):
            if j not in (0,1,2,3,6,8,9):continue
            w=np.zeros((3,14));w[0,0]=100;w[1,safe]=20;w[2,risk]=20
            w[1,1]=max(w[1,1],.1);w[1,3]=max(w[1,3],.01)
            w[2,5]=max(w[2,5],.1);w[2,10]=max(w[2,10],.01)
            choices.append((j,None,w.tolist()))
    else:
        for mode in (0,1):
            for safe in (1,2,3,4):
                w=np.asarray(initial).copy();w[1,:]=0;w[1,1]=.1;w[1,3]=.01;w[1,safe]=20
                choices.append((len(choices),mode,w.tolist()))
    return choices

def drive(job):
    row,options=job;env=environment(row);cache={};early_cache={};returns=[]
    for index,mode,weights in options:
        env.reset();early=backup();early.reset();past=(None,None);trace=[]
        while env.status is Status.RUNNING:
            v=env.view
            if (v,mode) not in cache:
                if mode is None:x,state=reserve_fields(v)
                else:
                    x,state=phase_fields(v,False)
                    if mode and not state[0]:
                        xx,ss=phase_fields(v,True)
                        if ss[0] or not state[2]:x,state=xx,ss
                cache[v,mode]=x,state
            x,(exact,renew,safe,mask)=cache[v,mode]
            if (exact or renew or observed_pair(v.memory)) and x.any():
                q=x@weights[0 if exact else 1 if safe else 2]
                q[[not(mask&(1<<a)) for a in range(8)]]=-1.e9;act=int(q.argmax())
            else:
                if (v,past) not in early_cache:
                    early.previous=past;early_cache[v,past]=MOVES.index(early.choose(v))
                act=early_cache[v,past]
            past=v.fuel_distance,v.repair_distance
            env.step(MOVES[act]);trace.append(act)
        returns.append(dict(index=index,success=int(env.status is Status.SUCCESS),steps=env.steps,
                            outcome=env.status.name,actions="".join(map(str,trace))))
    return dict(name=row['name'],geometry=row['geometry'],results=returns)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['reserve','phase'])
    p.add_argument('--workers',type=int,default=2);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    rr=rows('train');tiers=[[r for r in rr if r['tier']==f'H{i}'] for i in range(1,5)]
    batch=[r for I in zip(*tiers,strict=True) for r in I][:80]
    initial=json.loads((HERE/'train-reserve-weights.json').read_bytes())['weights']
    opts=population(a.stage,initial)
    with ProcessPoolExecutor(a.workers) as pool:
        ledger=list(pool.map(drive,[(r,opts) for r in batch]))
    metrics={j:(sum(r['results'][k]['success'] for r in ledger),sum(r['results'][k]['steps'] for r in ledger))
             for k,(j,_,_) in enumerate(opts)}
    winner=max(opts,key=lambda o:(metrics[o[0]][0],-metrics[o[0]][1],-o[0]))
    a.output.write_text(json.dumps(dict(stage=a.stage,winner=winner[0],mode=winner[1],weights=winner[2],
                                       metrics=metrics,ledger=ledger)),encoding='utf8')
    print(a.stage,winner[0],metrics[winner[0]],sha256(a.output.read_bytes()).hexdigest())
if __name__=='__main__':main()
