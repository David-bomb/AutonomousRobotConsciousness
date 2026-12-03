"""Independently count maps qualified by paired physical terminals, and refit if the gate is met."""
import json
import numpy as np
from rev_banks import HERE,FIT,put,sha
from rev_fit import train,SEEDS
def main():
    saved=set();shards=set();tiers=set();x=[];y=[];forks=0
    for j in FIT:
        for i in range(100):
            r=json.loads((HERE/'branches'/f'fit-{j:03}-{i:03}.json').read_bytes())
            for z in r['states']:
                if z['kind']!='joint':continue
                u=int(z['terminal_reverse'][0]=='SUCCESS')-int(z['terminal_W9'][0]=='SUCCESS');x.append(z['features']);y.append(u+1);forks+=1
                if u==1:saved.add(r['geometry']);shards.add(j);tiers.add(r['tier'])
    can=len(saved)>=12 and len(shards)>=3 and len(tiers)>=2
    fit=json.loads((HERE/'fit.json').read_bytes());model=json.loads((HERE/'terminal-model.json').read_bytes());assert can==fit['qualified']
    if can:
        xx=np.asarray(x,np.float64);m=xx.mean(0);sd=xx.std(0).clip(.08);assert np.array_equal(m,np.asarray(model['mean'])) and np.array_equal(sd,np.asarray(model['sd']))
        xx=((xx-m)/sd).clip(-5,5)
        for seed,old in zip(SEEDS,model['models'],strict=True):assert train(xx,np.asarray(y),seed)==old
    else:assert model=={'method':'low-stock'}
    put(HERE/'threshold-reproduction.json',dict(qualified=can,distinct_verified_rescued_geometries=sorted(saved),distinct_source_shards=sorted(shards),tiers=sorted(tiers),total_joint_training_pairs=forks,retrained_if_eligible=can,model=sha(HERE/'terminal-model.json')))
if __name__=='__main__':main()
