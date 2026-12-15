"""Learn on independent physical training prefixes and synthetic train-only uncertain exit lengths."""
import argparse
from hashlib import sha256
import json
import numpy as np
import torch
from torch.nn import functional as F
from directional import rotate,action_map
from goal_model import GoalNet,HERE,WIDTH,kernel
from fit_spatial import SOURCE

OUT=HERE/"goal-data";RECORD=WIDTH+10
def collect():
    OUT.mkdir(exist_ok=True);raw=SOURCE.read_bytes().splitlines();sizes={}
    for key,rows in [("train",raw[:8000]),("validation",raw[8000:8400])]:
        dst=OUT/(key+".bin");temp=dst.with_suffix(".partial");buf=np.empty((180,RECORD),np.uint8);total=0
        with temp.open("wb") as out:
            for i,line in enumerate(rows):
                r=json.loads(line);g=r["grid"];n=kernel.goal_samples("".join(g).encode(),len(g[0]),len(g),
                    r["fuel"],r["health"],int(r["geometry"][:8],16)^29511,len(buf),buf)
                assert 0<=n<=len(buf);out.write(buf[:n].tobytes());total+=n
                if (i+1)%1000==0:print(key,i+1,total,flush=True)
        temp.replace(dst);sizes[key]=total
    (HERE/"goal-samples.json").write_text(json.dumps(dict(source=str(SOURCE),rows=sizes,train=[0,8000],validation=[8000,8400]),indent=2),encoding="utf8")

def loss(net,arr,device,t):
    a=torch.from_numpy(arr).to(device);y=a[:,WIDTH:WIDTH+8].long();m=y<3;d=a[:,WIDTH+8].float()
    extra=a[:,WIDTH+9].float()/4
    sign,dist,reach=net(rotate(a[:,:WIDTH],t));sign=sign[:,action_map(t)]
    s=F.cross_entropy(sign[m],y[m]);decline=sign.log_softmax(2)[:,:,0].masked_fill(~m,-1.e4)
    good=(y==0).float();ranking=-(decline.log_softmax(1)*good/good.sum(1,keepdim=True).clamp_min(1)).sum(1).mean()
    length=F.cross_entropy(dist,(d.long()//4).clamp(max=35))
    stock=a[:,WIDTH-4:WIDTH-2].float()-100
    limit=torch.minimum(stock[:,0],2*stock[:,1]-1)
    weights=torch.tensor([0.,.5,1.,1.5,2.,3.,4.],device=device)
    robust=(d[:,None]+extra[:,None]*weights<=limit[:,None]).float()
    value=F.binary_cross_entropy_with_logits(reach,robust)
    total=s+.7*ranking+.6*length+.9*value
    hit=(y.gather(1,decline.argmax(1,keepdim=True))==0).float().mean()
    mae=((dist.softmax(1)*torch.arange(36,device=device)).sum(1)*4+1.5-d).abs().mean()
    return total,(hit,mae,((reach[:,0]>0)==robust[:,0].bool()).float().mean())

def fit(steps):
    seed=1397619;rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.set_num_threads(1)
    read=lambda k:np.memmap(OUT/(k+".bin"),dtype=np.uint8,mode="r").reshape(-1,RECORD)
    train=read("train");val=read("validation")
    supplies=train[:,WIDTH-4:WIDTH-2].astype(np.int16)-100
    fb=np.flatnonzero((supplies[:,0]>55)&(supplies[:,1]<75))
    critical=np.flatnonzero(np.abs(np.minimum(supplies[:,0],2*supplies[:,1]-1)-train[:,WIDTH+8].astype(np.int16))<12)
    decision=np.flatnonzero((train[:,WIDTH:WIDTH+8]<3).sum(1)>=3)
    probes=rng.choice(len(val),3072,replace=False)
    device="cuda" if torch.cuda.is_available() else "cpu";net=GoalNet().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.00075,weight_decay=.005)
    target=HERE/"goal.pt";history=[];best=-1.e3
    for i in range(1,steps+1):
        idx=np.r_[rng.integers(len(train),size=48),rng.choice(fb,32),rng.choice(critical,32),rng.choice(decision,32)]
        l,_=loss(net,np.asarray(train[idx]),device,int(rng.integers(8)));opt.zero_grad(set_to_none=True);l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if i in (steps*2//3,steps*9//10):
            for g in opt.param_groups:g["lr"]*=.4
        if i%300==0 or i==steps:
            net.eval()
            with torch.inference_mode():
                stats=np.mean([[float(z) for z in loss(net,np.asarray(val[b]),device,0)[1]] for b in np.array_split(probes,32)],axis=0)
            net.train();score=stats[0]+stats[2]-.009*stats[1]
            if score>best:
                best=score;tmp=target.with_suffix(".partial");torch.save({k:v.cpu() for k,v in net.state_dict().items()},tmp);tmp.replace(target)
            history.append([i,stats.tolist()]);print(i,stats,flush=True)
            (HERE/"goal-fit.json").write_text(json.dumps(dict(steps=i,seed=seed,training=len(train),validation=len(val),
                probe_metrics=["descending action","absolute goal distance error","direct resources classification"],
                history=history,weights_sha256=sha256(target.read_bytes()).hexdigest()),indent=2),encoding="utf8")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["collect","fit"]);p.add_argument("--steps",type=int,default=2700)
    a=p.parse_args();collect() if a.action=="collect" else fit(a.steps)
