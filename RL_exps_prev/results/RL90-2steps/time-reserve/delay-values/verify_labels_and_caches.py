"""Compare actual W9 rows, all canonical action labels, and cache-equivalent inference."""
import json
import numpy as np
from banks_delay import HERE,lines,save
from physical_delay import env,MOVES,Status
from native_delay import samples,inputs,oracle,INF
from infer_delay import encoded
from value_model import unpack,torch
def main():
    count=bits=cache=0;out=[]
    for f in sorted((HERE/'onpolicy').glob('*.json'))[:60]:
        j,i=map(int,f.stem.split('-'));q=json.loads(f.read_bytes());r=lines(HERE/'fresh'/f'train-{j:03}.jsonl')[i];aa=bytes.fromhex(q['actions']);x,y,m=samples(r,int(r['geometry'][:8],16)^6739,aa,q['first'],100);e=env(r);h=(None,None);pick={int(row[0]):k for k,row in enumerate(m)}
        for a in aa:
            k=pick.get(e.steps)
            if k is not None:
                xx,perm=inputs(e.view,h);assert np.array_equal(xx,x[k]);expected=oracle(r,e)<INF;stored=((y[k][perm,None]>>np.arange(11))&1).astype(bool);assert np.array_equal(expected,stored);count+=1;bits+=stored.size
                if cache<500:
                    with torch.inference_mode():
                        reference=unpack(torch.from_numpy(xx[None]),'cpu');fast,_=encoded(e.view,h);assert all(torch.equal(a,b) for a,b in zip(reference,fast))
                    cache+=1
            h=e.view.fuel_distance,e.view.repair_distance;e.step(MOVES[a])
        assert e.status.name==q['outcome'];out.append(dict(geometry=r['geometry'],length=len(aa),outcome=q['outcome'],tested=len(m)))
    save(HERE/'stored-label-audit.json',dict(frames=count,canonical_action_delays=bits,bitwise_identical_spatial_cache=cache,rows=out))
if __name__=='__main__':main()
