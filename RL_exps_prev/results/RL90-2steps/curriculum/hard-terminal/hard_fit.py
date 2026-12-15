"""Same physical action tails, net, optimizer and update count; only tier exposure changes."""
from collections import Counter
from hashlib import sha256
import json,os,sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from hard_banks import HERE,put,sha
import hard_policy as P
import numpy as np
import torch
from torch.nn import functional as TF
SEEDS=(73139,91373);MODES=('uniform','hard-mix','curriculum')
def load_data(prefixes,limit=None,explicit=None):
    arrays={k:[] for k in ('X','mask','win','own')};tiers=[];source=[];ids=set();shards={}
    for s in prefixes:
        files=sorted((HERE/'branches').glob(s+'-*.json'))
        if limit is not None:
            files=[f for f in files if int(f.name.split('-')[1])<limit]
        if explicit and s in explicit:
            files=[f for f in files if int(f.name.split('-')[1]) in explicit[s]]
        for f in files:
            a=json.loads(f.read_bytes());assert a['geometry'] not in ids;ids.add(a['geometry']);shards[f.name]=sha(f)
            k=len(a['states']);tiers.extend([int(a['tier'][1:])-1]*k);source.extend([s]*k)
            feat=f.with_suffix('.npz');assert sha(feat)==a['tensors']
            if k:
                with np.load(feat) as d:
                    for name in arrays:arrays[name].append(d[name])
    out={k:np.concatenate(v) for k,v in arrays.items()};out.update(tier=np.array(tiers),source=np.array(source),ids=ids,shards=shards)
    return out
def schedule(d,seed,mode,updates):
    rng=np.random.default_rng(seed+12551);m=d['mask'];y=d['win'];inform=((m&(y==1)).any(1)&(m&(y==0)).any(1))
    sets=[np.flatnonzero(d['tier']==t) for t in range(4)]
    def draw(t,n):
        idx=sets[t];w=np.ones(len(idx),np.float64)/len(idx);rare=inform[idx]
        if rare.any():w=.52*w+.48*rare/rare.sum()
        return rng.choice(idx,n,p=w/w.sum())
    quotas=np.array([[25,25,25,25],[10,10,30,50],[4,4,32,60],[1,1,33,65]]) if mode!='uniform' else np.full((4,4),25)
    phases=[]
    for q in quotas:
        segment=np.concatenate([draw(t,int(n*updates*40//400)) for t,n in enumerate(q)])
        rng.shuffle(segment);phases.append(segment)
    ids=np.concatenate(phases)
    if mode!='curriculum':rng.shuffle(ids)
    return ids.reshape(updates,40)
def loss(model,b):
    x,m,y,own=b;z=model(x,m);o=y[torch.arange(len(x),device=x.device),own]
    diff=y-o[:,None];pred=z[:,:,1];value=z[:,:,0]
    absolute=TF.binary_cross_entropy_with_logits(value[m],y[m])
    rel=TF.smooth_l1_loss(pred[m],diff[m],beta=.25)
    compare=y[:,:,None]-y[:,None,:];pair=m[:,:,None]&m[:,None,:]&(compare>0)
    delta=(value[:,:,None]-value[:,None,:])*.5+(pred[:,:,None]-pred[:,None,:])*1.5
    rank=(TF.softplus(-delta)*pair).sum()/pair.sum().clamp_min(1)
    return .68*absolute+.85*rel+.55*rank
def batch(d,ids,device):
    return [torch.as_tensor(d[k][ids],dtype=dt,device=device) for k,dt in (('X',torch.float32),('mask',torch.bool),('win',torch.float32),('own',torch.long))]
def desc(d):
    m=d['mask'];y=d['win'];o=d['own'];w9=y[np.arange(len(o)),o]
    return dict(geometries=len(d['ids']),forks=len(m),branches=int(m.sum()),tiers={str(t+1):dict(forks=int((d['tier']==t).sum()),mixed=int(((d['tier']==t)&(m&(y==1)).any(1)&(m&(y==0)).any(1)).sum()),save_forks=int(((d['tier']==t)&(w9==0)&(m&(y==1)).any(1)).sum()),lose_forks=int(((d['tier']==t)&(w9==1)&(m&(y==0)).any(1)).sum())) for t in range(4)},sources=dict(Counter(d['source'].tolist())),shards=d['shards'])
def train(seed,regime,fit,val,norm,updates,provisional=False):
    p=HERE/('provisional.pt' if provisional else f'{regime}-{seed}.pt')
    torch.manual_seed(seed);dev='cuda' if torch.cuda.is_available() else 'cpu'
    net=P.Net(fit['X'].shape[-1]);net.mu.copy_(torch.as_tensor(norm[0]));net.sd.copy_(torch.as_tensor(norm[1]));net.to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0015)
    ids=schedule(fit,seed,regime,updates);digest=sha256(ids.tobytes()).hexdigest();multiset=sha256(np.sort(ids.ravel()).tobytes()).hexdigest();hist=[]
    for i,group in enumerate(ids,1):
        net.train();opt.zero_grad(set_to_none=True);l=loss(net,batch(fit,group,dev));l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.5);opt.step()
        if i==3*updates//4:opt.param_groups[0]['lr']=.00035
        if i in (1,updates//4,updates//2,3*updates//4,updates):
            with torch.inference_mode():
                net.eval();evaluated=val if val else fit
                errors=[float(loss(net,batch(evaluated,slice(j,j+128),dev))) for j in range(0,len(evaluated['mask']),128)]
            hist.append([i,float(l.detach()),np.mean(errors).item()])
    state={k:v.cpu() for k,v in net.state_dict().items()};torch.save(dict(width=net.width,states=[state],gate=[.13,.55]),p)
    tier=fit['tier'];order=[[int((tier[block]==t).sum()) for t in range(4)] for block in np.array_split(ids,4)]
    idxfile=HERE/('provisional-order.npz' if provisional else f'order-{regime}-{seed}.npz');np.savez_compressed(idxfile,indices=ids)
    return dict(seed=seed,regime=regime,device=dev,width=net.width,file=p.name,sha256=sha(p),schedule=digest,multiset=multiset,phases=order,history=hist,indices=idxfile.name,updates=updates)
def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);early=sys.argv[1:]==['provisional']
    if not early:
        while not (HERE/'physical-budget-v2.json').exists():time.sleep(2)
    size={} if early else json.loads((HERE/'physical-budget-v2.json').read_bytes())
    approved={} if early else {'extension':size['extension_shards'],'val':size['validation_shards']}
    fit=load_data(['fit'] if early else ['fit','student','extension'],limit=4 if early else None,explicit=approved)
    if early:assert len(fit['ids'])==400
    else:assert len(fit['ids'])==1800+100*len(approved['extension'])
    val=None if early else load_data(['val'],explicit=approved)
    if val:assert len(val['ids'])==100*len(approved['val']) and not val['ids']&fit['ids']
    x=fit['X'][fit['mask']].astype(np.float32);norm=(x.mean(0),x.std(0).clip(.05));del x
    if early:
        put(HERE/'provisional-fit.json',dict(fit=desc(fit),model=train(SEEDS[0],'uniform',fit,None,norm,400,True)));return
    results={}
    for seed in SEEDS:
        for mode in MODES:
            p=HERE/f'fit-{mode}-{seed}.json'
            if not p.exists():put(p,train(seed,mode,fit,val,norm,1000))
            results[f'{mode}/{seed}']=json.loads(p.read_bytes())
        assert results[f'hard-mix/{seed}']['multiset']==results[f'curriculum/{seed}']['multiset']
    put(HERE/'fit.json',dict(fit=desc(fit),validation=desc(val),models=results,base_plan=sha(HERE/'plan.json')))
if __name__=='__main__':main()
