"""Independent replay with the diploma Environment, its legal moves and exact sensor maps."""
import json,random
from collections import Counter
from banks import HERE,SOURCE,lines,save,digest
from data import logs,sample
from encoder import inputs,WIDTH
from physical import env,MOVES,Status
from maze.grid import destination
import numpy as np
def test(row,actions,urgent,kind,seed,cap):
    x,meta=sample(row,actions,urgent,kind,seed,cap);e=env(row);h=(None,None);by={int(r[0]):(a,r) for a,r in zip(x,meta)}
    for i,a in enumerate(actions):
        if i in by:
            v=e.view;stored,m=by[i];vinput,perm=inputs(v,h);yy=np.empty(8,np.uint8)
            for j,move in enumerate(MOVES):
                pos=destination(e.level.grid,e.position,move);yy[perm[j]]=3 if pos is None else 1+e._lengths['F'][pos]-v.fuel_distance
            assert np.array_equal(stored[:WIDTH],vinput),(row['geometry'],i,'observation',np.flatnonzero(stored[:WIDTH]!=vinput)[:12]);assert np.array_equal(stored[WIDTH:],yy)
            assert list(map(int,m[1:9]))==[v.position[0]+len(v.memory[0])*v.position[1],v.fuel,v.health,v.fuel_distance,v.repair_distance,*[-1 if z is None else z for z in h],int(perm[a])]
        h=(e.view.fuel_distance,e.view.repair_distance);e.step(MOVES[a])
    return len(by),e.status.name
def main():
    r=lines(SOURCE);source=logs();rng=random.Random(891132711);ids=rng.sample(sorted(source),120);stored=[];counts=Counter();fresh=0
    for i,z in sorted(source.items()):stored.append(dict(index=i,geometry=z['geometry'],first_loss=z['first_loss'],base=dict(actions=z['base']['actions'],outcome=z['base']['outcome'])))
    p=HERE/'logged-trips.jsonl';p.write_text(''.join(json.dumps(q,separators=(',',':'))+'\n' for q in stored),encoding='utf8',newline='\n')
    for i in ids:
        z=source[i];n,end=test(r[i],bytes.fromhex(z['base']['actions']),z['first_loss'] if z['first_loss'] is not None else -1,1 if z['base']['outcome']=='SUCCESS' else 2,(89113571+i*773)%(2**32),110);assert end==z['base']['outcome'];counts[end]+=n
    for i in rng.sample(range(1500,4500),40):
        e=env(r[i]);aa=bytearray()
        while e.status==Status.RUNNING and len(aa)<160:
            moves=[j for j,m in enumerate(MOVES) if destination(e.level.grid,e.position,m) is not None];j=rng.choice(moves);aa.append(j);e.step(MOVES[j])
        n,end=test(r[i],bytes(aa),-1,1,3141+i,110);assert end==e.status.name;fresh+=n
    save(HERE/'physical-encoding-audit.json',dict(w9_maps=len(ids),w9_states=dict(counts),independent_random_maps=40,independent_random_states=fresh,checks=['879 public feature bytes','8 legal/directional BFS labels','position, stocks, current and preceding distances, recorded choice','terminal result'],source_trips=len(stored),source_sha=digest(p)));print('native matches',counts,fresh,flush=True)
if __name__=='__main__':main()
