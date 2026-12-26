"""Terminal gain/loss model conditional on the prespecified number of real, distinct rescued maps."""
from collections import Counter,defaultdict
import json,sys
from rev_banks import HERE,FIT,VALID,put,sha
import numpy as np
SEEDS=[49117,63893];GRID={'equal':[1.,0.],'double':[2.,.005],'fourfold':[4.,.010],'sevenfold':[7.,.025]}
def dataset(split):
    shards=FIT if split=='fit' else VALID;summary=defaultdict(lambda:defaultdict(Counter));save=defaultdict(set);lost=defaultdict(set)
    rows=[];manifest={};counterexamples=[];map_ids=set();donors=Counter();steps=0;pair_steps=0;classes=Counter()
    for j in shards:
        for i in range(100):
            f=HERE/'branches'/f'{split}-{j:03}-{i:03}.json';r=json.loads(f.read_bytes());assert r['shard']==j and r['index']==i and r['split']==split
            g=r['geometry'];assert g not in map_ids;map_ids.add(g);manifest[f.name]=sha(f);t=r['tier'];donors['new' if r['baseline_source']=='fresh W9' else 'archived W9']+=1
            steps+=r['terminal'][5];used=set()
            for tt in (t,'all'):
                c=summary[tt]['natural'];c.update(r['counts']);c['maps']+=1;c['W9_success']+=r['terminal'][0]=='SUCCESS'
                for kind in ('joint','fuel-only'):
                    c[kind+'_maps_with_disagreement']+=r['counts'].get(kind+'_disagree',0)>0
            for st in r['states']:
                p=tuple(st['position']);assert p not in used;used.add(p);kind=st['kind'];y=st['reward_change'];assert y in (-1,0,1)
                pair_steps+=len(st['reverse_suffix'])//2+r['terminal'][5]-st['step']
                for tt in (t,'all'):
                    c=summary[tt][kind];c['pairs']+=1;c[['loss','tie','gain'][y+1]]+=1;c['low_stock']+=st['low_stock'];c['low_stock_'+['loss','tie','gain'][y+1]]+=st['low_stock']
                if y==1:save[kind].add((g,j,t))
                if y==-1:lost[kind].add((g,j,t))
                if y:counterexamples.append(dict(geometry=g,shard=j,tier=t,kind=kind,step=st['step'],baseline=r['terminal'],reversed=st['terminal_reverse'],stock=[st['fuel'],st['health']],sensor=st['readings'],previous=st['previous_readings'],previous_position=st['previous_position'],position=st['position'],W9=st['W9'],reverse=st['reverse']))
                if kind=='joint':rows.append((st['features'],y,g,t,j,st['low_stock']));classes[y]+=1
            assert len(used)<=3
    facts={k:dict(rescue_maps=len(save[k]),lost_maps=len(lost[k]),rescue_shards=sorted({j for _,j,_ in save[k]}),rescue_tiers=sorted({t for _,_,t in save[k]}),saved_geometry=sorted(save[k]),lost_geometry=sorted(lost[k])) for k in ('joint','fuel-only')}
    report=dict(split=split,maps=len(map_ids),natural_steps=steps,paired_tail_steps=pair_steps,donors=donors,results=summary,different_outcomes=facts,files=manifest)
    put(HERE/(split+'-sources.json'),report);put(HERE/(split+'-training-pairs.json'),counterexamples)
    return rows,report,map_ids
def train(x,y,seed):
    rng=np.random.default_rng(seed);w=rng.normal(0,.001,(x.shape[1],3));b=np.log((np.bincount(y,minlength=3)+.5)/(len(y)+1.5))
    truth=np.eye(3)[y];velw=np.zeros_like(w);sqw=np.zeros_like(w);velb=np.zeros_like(b);sqb=np.zeros_like(b)
    for u in range(1,701):
        z=x@w+b;prob=np.exp(z-z.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True);err=(prob-truth)/len(y)
        gw=x.T@err+.0025*w;gb=err.sum(0);velw=.9*velw+.1*gw;sqw=.999*sqw+.001*gw*gw;velb=.9*velb+.1*gb;sqb=.999*sqb+.001*gb*gb
        lr=.025 if u<450 else .009;w-=lr*(velw/(1-.9**u))/(np.sqrt(sqw/(1-.999**u))+1e-8);b-=lr*(velb/(1-.9**u))/(np.sqrt(sqb/(1-.999**u))+1e-8)
    return dict(seed=seed,weight=w.tolist(),bias=b.tolist())
def probabilities(rows,config):
    x=np.asarray([r[0] for r in rows],np.float64);x=((x-np.asarray(config['mean']))/np.asarray(config['sd'])).clip(-5,5);allp=[]
    for m in config['models']:
        z=x@np.array(m['weight'])+np.array(m['bias']);p=np.exp(z-z.max(1,keepdims=True));allp.append(p/p.sum(1,keepdims=True))
    return np.mean(allp,axis=0)
def main():
    fit,rt,g1=dataset('fit');val,rv,g2=dataset('val');assert not g1&g2
    evidence=rt['different_outcomes']['joint'];qualified=evidence['rescue_maps']>=12 and len(evidence['rescue_shards'])>=3 and len(evidence['rescue_tiers'])>=2
    cfg={'method':'low-stock'};validation={}
    if qualified:
        x=np.asarray([r[0] for r in fit],np.float64);y=np.asarray([r[1]+1 for r in fit]);m=x.mean(0);sd=x.std(0).clip(.08);xn=((x-m)/sd).clip(-5,5)
        cfg=dict(method='learned',mean=m.tolist(),sd=sd.tolist(),models=[train(xn,y,s) for s in SEEDS])
        for stage,data in [('fit',fit),('val',val)]:
            p=probabilities(data,cfg);targets=np.asarray([r[1] for r in data]);u={}
            for n,(cost,fee) in GRID.items():
                use=p[:,2]-cost*p[:,0]>fee
                u[n]=dict(changed=int(use.sum()),gain=int(((targets==1)&use).sum()),loss=int(((targets==-1)&use).sum()))
            validation[stage]=u
    put(HERE/'terminal-model.json',cfg)
    put(HERE/'fit.json',dict(qualified=qualified,threshold=dict(rescued_maps=12,shards=3,tiers=2),actual=dict(rescued_maps=evidence['rescue_maps'],shards=len(evidence['rescue_shards']),tiers=len(evidence['rescue_tiers'])),fit_maps=len(g1),validation_maps=len(g2),joint_fit_forks=len(fit),joint_validation_forks=len(val),metrics=validation,model=sha(HERE/'terminal-model.json'),fit=sha(HERE/'fit-sources.json'),validation=sha(HERE/'val-sources.json'),registration=sha(HERE/'registration.json')))
    print('qualified',qualified,'saved maps',evidence['rescue_maps'],'joint states',len(fit),len(val),flush=True)
if __name__=='__main__':main()
