"""Reconstruct newly logged W9 trajectories as the exact ordinary frames used by both heads."""
import argparse,json,os,time
from banks_delay import HERE,lines
from native_delay import samples
from value_model import torch,unpack
import numpy as np
def encode(rows,dest):
    xs=[];ys=[];ms=[];ids=[];tier=[];geoms=[]
    for i,(r,q) in enumerate(rows):
        x,y,m=samples(r,int(r['geometry'][:8],16)^6739,bytes.fromhex(q['actions']),q['first'],100)
        xs.append(x);ys.append(y);ms.append(m);ids.extend([i]*len(x));tier.extend([int(r['tier'][1:])]*len(x));geoms.append(r['geometry'])
    x=np.concatenate(xs);slots=[[] for _ in range(4)];dev='cuda' if torch.cuda.is_available() else 'cpu'
    with torch.inference_mode():
        for i in range(0,len(x),384):
            for k,t in enumerate(unpack(torch.as_tensor(x[i:i+384],device=dev),dev)):slots[k].append(t.cpu().numpy().astype(np.float16 if k<2 else np.uint8,copy=False))
    out=dest.with_suffix('.partial')
    with out.open('wb') as ff:np.savez(ff,**{k:np.concatenate(v) for k,v in zip(('z','p','g','a'),slots)},y=np.concatenate(ys),m=np.concatenate(ms),geo=np.asarray(ids,np.uint8),tier=np.asarray(tier,np.uint8),geometry=np.asarray(geoms,dtype='S64'))
    os.replace(out,dest)
def main():
    q=argparse.ArgumentParser();q.add_argument('--count',type=int,default=1600);q.add_argument('--once',action='store_true');a=q.parse_args();torch.set_num_threads(1);d=HERE/'pair-encoded';d.mkdir(exist_ok=True)
    while True:
        progress=0
        for shard in range((a.count+99)//100):
            rr=lines(HERE/'fresh'/f'train-{shard:03}.jsonl');order=[u+25*t for u in range(25) for t in range(4)]
            for group in range(4):
                dest=d/f'{shard:03}-{group}.npz'
                if dest.exists():progress+=1;continue
                selected=order[group*25:(group+1)*25];files=[HERE/'onpolicy'/f'{shard:03}-{i:03}.json' for i in selected]
                if not all(f.exists() for f in files):continue
                encode([(rr[i],json.loads(f.read_bytes())) for i,f in zip(selected,files)],dest);print(dest.name,flush=True);progress+=1
        if a.once or progress>=4*((a.count+99)//100):return
        time.sleep(10)
if __name__=='__main__':main()
