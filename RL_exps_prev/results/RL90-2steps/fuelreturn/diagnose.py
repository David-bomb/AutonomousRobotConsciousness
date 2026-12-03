"""Train-only first irreversible decision, measured by a period-two full-map teacher."""
import json,sys
from importlib import import_module
import numpy as np
from runtime import HERE,bank,env_for,MOVES,save
from fuel_policy import raw

def main():
    name=sys.argv[1];idx=int(sys.argv[2]) if len(sys.argv)>2 else 0
    split=name.rsplit('-',1)[1];assert split in ('fit','pick')
    rows={r['name']:r for r in bank(split)};teacher_type=import_module('results.RL-2steps.shared.teacher').Teacher
    result=[]
    for ln in (HERE/(name+'.jsonl')).read_bytes().splitlines():
        row=json.loads(ln);s=next(o for o in row['results'] if o['index']==idx)
        if s['outcome']=='SUCCESS':continue
        e=env_for(rows[row['name']]);teacher=teacher_type(e.level);actions=s['actions']
        def state(t):
            e.reset();pair=(None,None)
            for a in actions[:t]:
                pair=e.view.fuel_distance,e.view.repair_distance;e.step(MOVES[int(a)])
            return pair
        lo,hi=0,len(actions)
        while hi-lo>1:
            mid=(lo+hi)//2;state(mid)
            if teacher.scores(e).min()<10**8:lo=mid
            else:hi=mid
        pair=state(lo);v=e.view;qs=teacher.scores(e);good=np.flatnonzero(qs<10**8)
        x,info=raw(v,'geometry')
        result.append(dict(name=row['name'],t=lo,first_f=s['first_f'],first_r=s['first_r'],activated=s['activated'],
            condition=[bool(e.refuels),bool(e.repairs)],outcome=s['outcome'],xy=v.position,past=pair,
            stocks=[v.fuel,2*v.health-1],read=[v.fuel_distance,v.repair_distance],
            goals=list(map(int,info[:8])),move=int(actions[lo]),good=good.tolist(),grad=teacher.gradients(e).tolist(),
            current_f=bool(e.refuels),turnback=v.last_move.value if v.moved else None))
    save(HERE/(name+'-fatal.json'),result)
    from collections import Counter
    print(Counter(tuple(r['condition']) for r in result))
    for z in result:
        if any(z['condition']):print(z['name'],z['t'],z['condition'],z['stocks'],z['read'],z['goals'][:5],z['move'],z['good'])
if __name__=='__main__':main()
