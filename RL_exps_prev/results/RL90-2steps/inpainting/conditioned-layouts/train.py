"""Train the shared-geometry 2x2 conditional field and an observation-only latent family posterior."""
from common import HERE,FRESH,FAMILIES,env,step,legal,Status,split,read,write,sha
from conditioning import public_vector
from collections import Counter
import json
import random
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)

OFFSETS=((-1,0),(-1,1),(0,-1),(1,-1),(2,0),(2,1),(0,2),(1,2),(-2,0),(0,-2),(3,0),(0,3))
TILE=((0,0),(1,0),(0,1),(1,1))

def labels(grid):
    b=np.array([[c!="#" for c in s] for s in grid],np.int32);h,w=b.shape
    padded=np.pad(b,3);x,y=np.meshgrid(np.arange(1,w-1,2),np.arange(1,h-1,2))
    def pack(offsets):
        a=np.zeros(x.shape,np.int32)
        for i,(dx,dy) in enumerate(offsets):a+=padded[3+y+dy,3+x+dx]<<i
        return a.ravel()
    return pack(OFFSETS),pack(TILE)

def trajectory(r):
    e=env(r);old=(None,None);rng=random.Random(int(r["geometry"][:14],16));seen=Counter();vectors=[]
    for t in range(18):
        if e.status is not Status.RUNNING:break
        v=e.view;x,y=e.position;seen[(x,y)]+=1
        if t in (0,3,9,17):vectors.append(public_vector(v,old))
        options=legal(v)
        def value(a):
            from common import MOVES
            dx,dy=MOVES[a].value;return rng.random()-min(4,seen[(x+dx,y+dy)])*.73
        old=step(e,max(options,key=value))
    return vectors

def tables(hist):
    aggregate=hist.reshape(4,16,256,16).sum(axis=1)
    smaller=aggregate.sum(axis=1);smaller=(smaller+.01)/(smaller.sum(axis=1,keepdims=True)+.16)
    partial=np.zeros((4,3**8,16),np.float64);codes=np.arange(256)
    for m in range(256):
        idx=sum((np.where((m>>j)&1,(codes>>j)&1,2))*(3**j) for j in range(8))
        for k in range(4):np.add.at(partial[k],idx,aggregate[k])
    partial=(partial+8*smaller[:,None,:]+.00002)/(partial.sum(axis=2,keepdims=True)+8.00032)
    exact8=(aggregate+8*smaller[:,None,:]+.00002)/(aggregate.sum(axis=2,keepdims=True)+8.00032)
    prior=exact8[:,np.arange(4096)%256]
    full=(hist+18*prior+.00002)/(hist.sum(axis=2,keepdims=True)+18.00032)
    p=HERE/"layout-weights.bin"
    with p.open("wb") as f:
        f.write(b"TILEv001");f.write(partial.astype("<f4").tobytes());f.write(full.astype("<f4").tobytes())
    return full

def family_fit(x,y,tr):
    x=torch.tensor(np.stack(x));y=torch.tensor(y);tr=torch.tensor(tr)
    mu=x[tr].mean(0);sd=x[tr].std(0).clamp_min(.06);x=(x-mu)/sd
    torch.manual_seed(76033);net=nn.Sequential(nn.Linear(x.shape[1],48),nn.Tanh(),nn.Linear(48,4))
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002);gen=torch.Generator().manual_seed(4481)
    train_ids=torch.where(tr)[0];val_ids=torch.where(~tr)[0];best=100;losses=[];state=None
    for ep in range(25):
        if ep in (12,20):
            for group in opt.param_groups:group["lr"]*=.5
        for ids in train_ids[torch.randperm(len(train_ids),generator=gen)].split(512):
            opt.zero_grad();loss=nn.functional.cross_entropy(net(x[ids]),y[ids]);loss.backward();opt.step()
        with torch.no_grad():
            logits=net(x[val_ids]);val=nn.functional.cross_entropy(logits,y[val_ids]).item()
        losses.append(val)
        if val<best:best=val;state={k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():acc=float((net(x[val_ids]).argmax(-1)==y[val_ids]).float().mean())
    np.savez_compressed(HERE/"family.npz",mean=mu.numpy(),std=sd.numpy(),
        w1=state["0.weight"].numpy(),b1=state["0.bias"].numpy(),w2=state["2.weight"].numpy(),b2=state["2.bias"].numpy())
    return dict(losses=losses,validation_accuracy=acc,train_rows=len(train_ids),validation_rows=len(val_ids))

def main():
    hist=np.zeros((4,4096,16),np.int64);test=np.zeros_like(hist);x=[];y=[];tr=[];records=[];sources={};seen=set()
    for file in sorted(FRESH.glob("train-*.jsonl")):
        sources[file.name]=sha(file)
        for line in file.read_bytes().splitlines():
            r=json.loads(line);g=r["geometry"];assert g not in seen;seen.add(g)
            k=FAMILIES.index(r["family"]);is_train=split(g)=="train";context,target=labels(r["grid"])
            np.add.at(hist[k] if is_train else test[k],(context,target),1)
            vectors=trajectory(r);x.extend(vectors);y.extend([k]*len(vectors));tr.extend([is_train]*len(vectors))
            records.append([r["name"],g,split(g),r["family"]])
        if len(records)%1000==0:print("training geometries",len(records),flush=True)
    full=tables(hist);fit=family_fit(x,y,tr)
    prior=hist.sum(axis=1)+.001;prior=prior/prior.sum(axis=1,keepdims=True)
    fit.update(training_geometries=sum(s[2]=="train" for s in records),validation_geometries=sum(s[2]=="validation" for s in records),
        validation_patch_nll=float(-(np.log(full)*test).sum()/test.sum()),independent_prior_joint_nll=float(-(np.log(prior[:,None,:])*test).sum()/test.sum()),
        tile_count=int(hist.sum()),families=FAMILIES,field=sha(HERE/"layout-weights.bin"),posterior=sha(HERE/"family.npz"))
    write(HERE/"train-manifest.json",dict(records=records,sources=sources));write(HERE/"training.json",fit);print(fit,flush=True)
if __name__=="__main__":main()
