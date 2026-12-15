"""Absolute terminal action-value heads with within-stock preference supervision."""
import numpy as np
if __package__:
    from .model import extend
else:
    from model import extend

def train_network(records,keys,augmented):
    import torch
    from torch import nn
    torch.set_num_threads(1);torch.manual_seed(53017+int(augmented))
    raw=[];target=[];weights=[];preferred=[];negative=[];rankweights=[]
    for r in records:
        stocks=r["budgets"]
        if not stocks:continue
        train=stocks if augmented else stocks[:1]
        for b in train:
            df,dh=b["delta"];near=np.exp([-abs(df-z["delta"][0])/2.5-abs(dh-z["delta"][1])/1.35 for z in stocks])
            near/=near.sum();local=[]
            for a,v in b["features"].items():
                hit=int(b["trips"][a]["outcome"]=="SUCCESS")
                smoothed=near@np.array([z["trips"][a]["outcome"]=="SUCCESS" for z in stocks]) if augmented else hit
                idx=len(raw);local.append((idx,hit));raw.append(v);target.append([hit,smoothed])
                weights.append(1/(len(train)*len(b["features"])))
            wins=[i for i,h in local if h];losses=[i for i,h in local if not h]
            for i in wins:
                for j in losses:
                    preferred.append(i);negative.append(j);rankweights.append(1/(len(train)*len(wins)*len(losses)))
    x=extend(raw,keys);mu=x.mean(0);sd=np.maximum(.22,x.std(0))
    tensor=lambda a:torch.tensor(a,dtype=torch.float32)
    x=tensor(np.clip((x-mu)/sd,-3,3));y=tensor(target);w=tensor(weights)
    model=nn.Sequential(nn.Linear(x.shape[1],32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,2))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.045)
    pos=torch.tensor(preferred,dtype=torch.long);neg=torch.tensor(negative,dtype=torch.long);rw=tensor(rankweights)
    # A fixed early stop, chosen prior to the physical selection run. No validation outcomes enter this fit.
    for _ in range(90):
        optimizer.zero_grad();z=model(x)
        bce=nn.functional.binary_cross_entropy_with_logits(z,y,reduction="none").mean(1)
        loss=(w*bce).sum()/w.sum()
        if len(pos):
            rank=nn.functional.softplus(-(z[pos,0]-z[neg,0]))
            loss=loss+.42*(rw*rank).sum()/rw.sum()
        loss.backward();optimizer.step()
    arr=[]
    for layer in (model[0],model[2],model[4]):
        arr.append([layer.weight.detach().numpy().T.tolist(),layer.bias.detach().numpy().tolist()])
    return dict(mu=mu.tolist(),sd=sd.tolist(),layers=arr,observations=len(y),rank_pairs=len(pos))

def estimate(raw,keys,model):
    x=extend(raw,keys)[0];x=np.clip((x-model["mu"])/model["sd"],-3,3)
    for i,(weights,bias) in enumerate(model["layers"]):
        x=x@weights+bias
        if i<2:x=np.tanh(x)
    return 1/(1+np.exp(-np.clip(x,-25,25)))
