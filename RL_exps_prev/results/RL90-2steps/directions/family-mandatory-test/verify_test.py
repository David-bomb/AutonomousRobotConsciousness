"""Replay recorded physical paths and grade actual F increments only after decisions are recorded."""
import argparse,json
from collections import Counter,defaultdict
from register_test import HERE,DIP,lines,save,digest
from ride_test import env,MOVES
from mandatory_policy import eligible,bounds,risk,backend
from first_refuel import no_prior_fuel
from maze.grid import destination
def main():
    p=argparse.ArgumentParser();p.add_argument('bank',choices=['pick','first','second','secondary']);b=p.parse_args().bank;path=HERE/(b+'-routes.jsonl');rows=lines(path);key=json.loads((HERE/'freeze.json').read_bytes())['preset'];names=['parent','previous','proof','ordinary-'+key,'family-'+key];metrics=defaultdict(Counter);witness=[]
    if b=='secondary':
        src=lines(DIP/'results/E-0016/sequence/spatial/large.jsonl');rr=[src[r['source_index']] for r in rows];names=['parent','previous','proof','ordinary','family']
    else:rr=lines(HERE/(b+'-maps.jsonl'))
    for r,pack in zip(rr,rows):
        root=pack['trips']['parent'];base_path=bytes.fromhex(root['actions'])
        for n in names:
            d=pack['trips'][n];aa=bytes.fromhex(d['actions']);ed={q[0]:q for q in d['changes']};e=env(r);h=None,None;first=None
            for t,a in enumerate(aa):
                v=e.view
                if t in ed:
                    z=ed[t];old=z[1];assert z[2:]==[a,v.fuel,v.fuel_distance,v.health,v.repair_distance];g=v.fuel-v.fuel_distance;truth=[]
                    for j in (old,a):truth.append(e._lengths['F'][destination(e.level.grid,e.position,MOVES[j])]-v.fuel_distance)
                    if n!='previous':
                        assert eligible(v) and g in (0,1);possible,allowed,bad=bounds(v,h)
                        assert allowed[a]
                        for j,m in enumerate(MOVES):
                            pos=destination(e.level.grid,e.position,m)
                            if pos is not None:assert possible[j,1+e._lengths['F'][pos]-v.fuel_distance],(b,r['name'],t,j)
                    metrics[n][f'slack {g} / true ({truth[0]},{truth[1]})']+=1;metrics[n]['true invalid parent then viable alternative']+=int(truth[0]>=g and truth[1]<g);metrics[n]['true viable parent then invalid alternative']+=int(truth[0]<g and truth[1]>=g)
                    if first is None:
                        first=dict(step=t,position=v.position,window=v.window,memory=v.memory,goal=[v.dx,v.dy],stocks=[v.fuel,v.health],sensors=[v.fuel_distance,v.repair_distance],previous=h,prior_fuel_ruled_out=no_prior_fuel(v.memory,v.position,v.fuel),actions=[old,a],true_F_deltas=truth)
                        if n.startswith(('ordinary','family')):
                            q=risk(n.split('-')[0],v,h);first['predicted_failure']=[round(float(q[j]),5) for j in (old,a)]
                h=v.fuel_distance,v.repair_distance;e.step(MOVES[a])
            assert [e.status.name,e.fuel,e.health,e.refuels,e.repairs,len(aa)]==[d[k] for k in ('outcome','fuel','health','refuels','repairs','length')];fork=next((i for i,(x,y) in enumerate(zip(base_path,aa)) if x!=y),None);assert fork==(None if first is None else first['step']);assert fork is not None or base_path==aa
            metrics[n]['maps']+=1
            if first is not None:witness.append(dict(index=pack['index'],geometry=r['geometry'],tier=r['tier'],arm=n,baseline=root['outcome'],alternative=d['outcome'],first=first))
    save(HERE/(b+'-witnesses.json'),witness);save(HERE/(b+'-audit.json'),dict(source=digest(path),arms={k:dict(t) for k,t in metrics.items()},witness_sha=digest(HERE/(b+'-witnesses.json'))));print('replayed',b,len(rows),len(witness),flush=True)
if __name__=='__main__':main()
