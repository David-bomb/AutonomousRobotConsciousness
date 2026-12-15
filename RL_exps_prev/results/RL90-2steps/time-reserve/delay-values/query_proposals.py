"""Ask the actual frozen parent on difficult but physically attained independent training frames."""
import argparse,ctypes as ct,os,json
import numpy as np
from banks_delay import HERE,lines
from native_delay import integer,byte,short,inputs,WIDTH
from physical_delay import base,MOVES
from maze.interface import Observation
from value_model import unpack,torch
def main():
    q=argparse.ArgumentParser();q.add_argument('offset',type=int);q.add_argument('stride',type=int);a=q.parse_args();torch.set_num_threads(1)
    lib=ct.CDLL(str(HERE/'reserve_snap.dll'));fn=lib.delay_snapshots;ci=ct.c_int;fn.argtypes=[ct.c_char_p,ci,ci,ci,ci,ct.c_uint,ci,byte,short,integer,byte,integer];fn.restype=ci
    rawout=HERE/'extra-proposals';rawout.mkdir(exist_ok=True);out=HERE/'extra-encoded';out.mkdir(exist_ok=True)
    for j in range(a.offset,40,a.stride):
        dest=out/f'new-{j:03}.npz'
        if dest.exists():continue
        rows=lines(HERE/'extra'/f'new-{j:03}.jsonl');xs=[];ys=[];ms=[];ids=[];tiers=[];shas=[];aud=[]
        for i,r in enumerate(rows):
            grid=r['grid'];w=len(grid[0]);h=len(grid);goal=next((row.index('B'),yy) for yy,row in enumerate(grid) if 'B' in row);cap=60
            x=np.empty((cap,WIDTH),np.uint8);y=np.empty((cap,8),np.uint16);m=np.empty((cap,18),np.int32);sn=np.empty((cap,h,w),np.uint8);perm=np.empty((cap,8),np.int32)
            seed=int(r['geometry'][2:10],16);n=fn(''.join(grid).encode(),w,h,r['fuel'],r['health'],seed,cap,x,y,m,sn,perm);rnd=np.random.default_rng(seed)
            b=0;pos=y[:n]&1;l=((m[:n,9,None]>>np.arange(8))&1).astype(bool);mixed=pos.any(1)&((pos==0)&l).any(1);area=y[:n].max(1)!=np.where(l,y[:n],65535).min(1);early=m[:n,10]+m[:n,11]==0;wide=m[:n,2]-m[:n,4]>8
            chosen=set()
            for cond,quota in ((mixed&early&wide,3),(mixed&early,3),(mixed&~early,4),(area&~mixed,3),(~area,2)):
                avail=[t for t in np.flatnonzero(cond) if t not in chosen];chosen.update(rnd.choice(avail,min(len(avail),quota),replace=False).tolist())
            for t in sorted(chosen):
                mt=m[t].copy();px=int(mt[1]%w);py=int(mt[1]//w);mem=tuple(bytes(rr).decode('ascii') for rr in sn[t]);window=tuple(mem[yy][px-1:px+2] for yy in range(py-1,py+2));last=int(mt[14]);past=tuple(None if k<0 else int(k) for k in mt[6:8]);v=Observation(mem,window,(px,py),goal[0]-px,goal[1]-py,int(mt[4]),int(mt[5]),int(mt[2]),int(mt[3]),MOVES[last] if last<8 else None,True if last<8 else None);oq=base(v,past);act=int(oq.argmax());mt[8]=perm[t,act]
                if i%20==0:
                    ax,pm=inputs(v,past);assert np.array_equal(ax,x[t]) and np.array_equal(pm,perm[t])
                xs.append(x[t].copy());ys.append(y[t].copy());ms.append(mt);ids.append(i);tiers.append(int(r['tier'][1:]));aud.append([i,int(t),act,int(mt[8])])
            shas.append(r['geometry'])
        x=np.stack(xs);items=dict(y=np.stack(ys),m=np.stack(ms),geo=np.asarray(ids,np.uint8),tier=np.asarray(tiers,np.uint8),geometry=np.asarray(shas,dtype='S64'))
        rawdest=rawout/f'new-{j:03}.npz';tmp=rawdest.with_suffix('.partial')
        with tmp.open('wb') as ff:np.savez_compressed(ff,x=x,proposals=np.asarray(aud,np.int32),**items)
        os.replace(tmp,rawdest);slots=[[] for _ in range(4)]
        with torch.inference_mode():
            for n0 in range(0,len(x),128):
                for k,t in enumerate(unpack(torch.from_numpy(x[n0:n0+128]),'cpu')):slots[k].append(t.numpy().astype(np.float16 if k<2 else np.uint8,copy=False))
        tmp=dest.with_suffix('.partial')
        with tmp.open('wb') as ff:np.savez(ff,**{k:np.concatenate(v) for k,v in zip(('z','p','g','a'),slots)},**items)
        os.replace(tmp,dest);print('counterfactual',j,len(x),flush=True)
if __name__=='__main__':main()
