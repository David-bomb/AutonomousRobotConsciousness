import numpy as np

def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-25,25)))

def fit_head(records,extra,seed):
    import torch
    from torch import nn
    torch.set_num_threads(1);torch.manual_seed(seed)
    feat=[];labels=[];weights=[];pos=[];neg=[];pweights=[]
    for rec in records:
        per=[]
        for r in rec['rows']:
            options=sorted(set(r['walk'])|set(r['simple']))
            if len(options)<2:continue
            contrasts=[(a,b) for a in options if a in r['true'] for b in options if b not in r['true']]
            if contrasts:per.append((r,options,contrasts))
        for r,options,contrasts in per:
            indexes={}
            for a in options:
                v,g=r['x'][str(a)];indexes[a]=len(feat);feat.append(v+g if extra else v);labels.append(float(a in r['true']))
                weights.append(1/(len(per)*len(options)))
            for a,b in contrasts:pos.append(indexes[a]);neg.append(indexes[b]);pweights.append(1/(len(per)*len(contrasts)))
    x=np.asarray(feat);mu=np.median(x,axis=0);sd=np.maximum(.15,x.std(0));z=np.clip((x-mu)/sd,-4,4)
    delta=z[pos]-z[neg];ww=np.asarray(pweights);ww/=ww.mean()
    beta=np.linalg.solve((delta.T*ww)@delta+max(15.,.2*len(records))*np.eye(z.shape[1]),delta.T@ww)
    m=nn.Sequential(nn.Linear(z.shape[1],28),nn.Tanh(),nn.Linear(28,1));opt=torch.optim.AdamW(m.parameters(),lr=.006,weight_decay=.02)
    tx=torch.tensor(z,dtype=torch.float32);ty=torch.tensor(labels);tw=torch.tensor(weights,dtype=torch.float32);tw/=tw.sum()
    tp=torch.tensor(pos);tn=torch.tensor(neg);pw=torch.tensor(pweights,dtype=torch.float32);pw/=pw.sum()
    for _ in range(125):
        out=m(tx).flatten();loss=(nn.functional.binary_cross_entropy_with_logits(out,ty,reduction='none')*tw).sum()
        loss+=.65*(nn.functional.softplus(out[tn]-out[tp])*pw).sum();opt.zero_grad();loss.backward();opt.step()
    w1,b1,w2,b2=[t.detach().numpy().tolist() for t in m.parameters()]
    return dict(mu=mu.tolist(),sd=sd.tolist(),beta=beta.tolist(),w1=w1,b1=b1,w2=w2[0],b2=b2[0],rows=len(feat),pairs=len(pos))

def predict(x,model):
    z=np.clip((np.asarray(x)-model['mu'])/model['sd'],-4,4)
    lin=sigmoid(2*z@model['beta']);deep=sigmoid(np.tanh(z@np.asarray(model['w1']).T+model['b1'])@model['w2']+model['b2'])
    return .4*lin+.6*deep
