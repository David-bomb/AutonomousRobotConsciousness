"""At outcome-changing first disagreements, inspect each fixed policy on the very same public view."""
import json
from register_test import HERE,lines,save
from ride_test import env,MOVES
from mandatory_policy import backend,scores,action,eligible,risk,bounds
from first_refuel import no_prior_fuel
from maze.grid import destination
def main():
    key=json.loads((HERE/'freeze.json').read_bytes())['preset'];result=[]
    for bank in ('pick','first','second'):
        maps=lines(HERE/(bank+'-maps.jsonl'));rr=lines(HERE/(bank+'-routes.jsonl'))
        for i,(m,z) in enumerate(zip(maps,rr)):
            base=z['trips']['parent'];arms={'previous':'previous','proof':'proof','ordinary':'ordinary-'+key,'family':'family-'+key};forks={}
            for n,s in arms.items():
                d=z['trips'][s]
                if (base['outcome']=='SUCCESS')!=(d['outcome']=='SUCCESS') and d['changes']:forks.setdefault(d['changes'][0][0],[]).append(n)
            if not forks:continue
            e=env(m);h=(None,None)
            for t,b in enumerate(bytes.fromhex(base['actions'])):
                v=e.view
                if t in forks:
                    q=scores(v,h);assert int(q.argmax())==b;available=bounds(v,h)[1];pred={n:risk(n,v,h) for n in ('ordinary','family')};chosen={n:action(n,key,v,h,q) for n in arms};actual={a:e._lengths['F'][pos]-v.fuel_distance for a,mv in enumerate(MOVES) if (pos:=destination(e.level.grid,e.position,mv)) is not None};result.append(dict(bank=bank,index=i,geometry=m['geometry'],step=t,changed_terminal=forks[t],parent=b,selected=chosen,mandatory_and_slack=eligible(v),no_prior_fuel=no_prior_fuel(v.memory,v.position,v.fuel),slack=v.fuel-v.fuel_distance,stocks=[v.fuel,v.health],readings=[v.fuel_distance,v.repair_distance],previous=h,allowed=available.tolist(),preferred_order=q.argsort()[::-1].tolist(),risk={n:z.round(5).tolist() for n,z in pred.items()},true_F_delta=actual));
                if t==max(forks):break
                h=v.fuel_distance,v.repair_distance;e.step(MOVES[b])
    save(HERE/'decisive-forks.json',result);print('decisive',[(v['bank'],v['index'],v['step'],v['parent'],v['selected'],v['risk']['family'][v['parent']]) for v in result],flush=True)
if __name__=='__main__':main()
