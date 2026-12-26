"""Collect physical trajectories, deduplicate by geometry, and stream compressed raw labels."""
import argparse,os,time
import numpy as np
from banks_delay import HERE,SOURCE,FAM,lines
from native_delay import samples
def batches():
    logs=lines(FAM/'logged-trips.jsonl');other=lines(FAM/'source-starts.jsonl');source=lines(SOURCE);known={}
    for r in logs:known[r['geometry']]=(source[r['index']],bytes.fromhex(r['base']['actions']),r['first_loss'])
    for r in other:known.setdefault(r['geometry'],(source[r['index']],bytes.fromhex(r['trips']['parent']['actions']),None))
    rows=list(known.values())
    for i in range(0,len(rows),80):yield f'w9-{i//80:03}',rows[i:i+80]
    paths=sorted((HERE/'fresh').glob('valid-*.jsonl'))+sorted((HERE/'fresh').glob('train-*.jsonl'))
    for p in paths:yield p.stem,[(r,b'',None) for r in lines(p)]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('offset',type=int);ap.add_argument('stride',type=int);a=ap.parse_args();dst=HERE/'data';dst.mkdir(exist_ok=True)
    for j,(name,rr) in enumerate(batches()):
        if j%a.stride!=a.offset:continue
        p=dst/(name+'.npz')
        if p.exists():continue
        start=time.monotonic();xs=[];ys=[];ms=[];ids=[];tiers=[];shas=[]
        for i,(r,aa,urgent) in enumerate(rr):
            xx,yy,mm=samples(r,int(r['geometry'][:8],16),aa,urgent,cap=(84 if aa else 44))
            xs.append(xx);ys.append(yy);ms.append(mm);ids.extend([i]*len(xx));tiers.extend([int(r['tier'][1:])]*len(xx));shas.append(r['geometry'])
        tmp=p.with_suffix('.partial')
        with tmp.open('wb') as f:np.savez_compressed(f,x=np.concatenate(xs),y=np.concatenate(ys),m=np.concatenate(ms),geo=np.asarray(ids,np.uint8),tier=np.asarray(tiers,np.uint8),geometry=np.asarray(shas,dtype='S64'))
        os.replace(tmp,p)
        if j<32 or j%12<a.stride:print(name,len(ids),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
