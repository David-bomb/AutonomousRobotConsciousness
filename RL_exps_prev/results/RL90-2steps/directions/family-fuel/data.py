"""Collect deterministic physically reached snapshots from original-stock trips, including logged W9 choices."""
import argparse,json
from collections import Counter
from banks import HERE,LAB,SOURCE,FAMILIES,lines,save
from encoder import np,lib,WIDTH,REC
DATA=HERE/'data'
def logs():
    local=HERE/'logged-trips.jsonl'
    if local.is_file():return {r['index']:r for r in lines(local)}
    parts={};base=LAB/'projects/diplom-rl90-late/terminal-options'
    for name,offset in [('original',0),('fit',6800)]:
        for z in lines(base/(name+'-base.jsonl')):parts[offset+z['index']]=z
    return parts
def validate_index(i):return (200<=i<300 or 6960<=i<7060 or 10000<=i<10800)
def sample(row,raw,urgent,source,seed,cap):
    grid=row['grid'];actions=np.frombuffer(raw or b'\x00',np.uint8);features=np.empty((cap,REC),np.uint8);meta=np.empty((cap,16),np.int32)
    n=lib().fuel_samples(''.join(grid).encode(),len(grid[0]),len(grid),row['fuel'],row['health'],actions,len(raw),urgent,source,seed,cap,features,meta);assert 0<=n<=cap
    return features[:n],meta[:n]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('kind',choices=['walk','logged','pick']);ap.add_argument('--start',type=int,default=0);ap.add_argument('--count',type=int,default=12000);ap.add_argument('--cap',type=int,default=84);a=ap.parse_args();DATA.mkdir(exist_ok=True)
    bank=lines(HERE/'pick-maps.jsonl') if a.kind=='pick' else lines(SOURCE);logged=logs() if a.kind=='logged' else {};ids=list(range(a.start,min(len(bank),a.start+a.count)));ids=[i for i in ids if i in logged] if a.kind=='logged' else ids
    for begin in range(0,len(ids),80):
        chunk=ids[begin:begin+80];p=DATA/f'{a.kind}-{chunk[0]:05}-{chunk[-1]:05}.npz'
        if p.exists():continue
        feat=[];mt=[];idx=[];fam=[];tier=[];hold=[]
        for i in chunk:
            r=bank[i];z=logged.get(i);raw=bytes.fromhex(z['base']['actions']) if z else b'';urgent=z['first_loss'] if z and z['first_loss'] is not None else -1
            source=0 if not z else 1 if z['base']['outcome']=='SUCCESS' else 2
            if z:assert z['geometry']==r['geometry']
            features,meta=sample(r,raw,urgent,source,(89113571+i*773)%(2**32),a.cap);n=len(meta);feat.append(features);mt.append(meta.astype(np.int16));idx.extend([i]*n);fam.extend([FAMILIES.index(r['family'])]*n);tier.extend([int(r['tier'][1:])]*n);hold.extend([validate_index(i) or a.kind=='pick']*n)
        tmp=p.with_suffix('.partial')
        with tmp.open('wb') as f:np.savez_compressed(f,x=np.concatenate(feat),meta=np.concatenate(mt),idx=np.asarray(idx,np.int16),fam=np.asarray(fam,np.uint8),tier=np.asarray(tier,np.uint8),valid=np.asarray(hold,np.bool_))
        tmp.replace(p);print(a.kind,chunk[-1],len(idx),flush=True)
if __name__=='__main__':main()
