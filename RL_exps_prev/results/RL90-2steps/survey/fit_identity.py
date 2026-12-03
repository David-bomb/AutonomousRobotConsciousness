import argparse
import ctypes as ct
from hashlib import sha256
import json
import numpy as np
import torch
from torch.nn import functional as F
from identity_model import IdentityNet,HERE,WIDTH
from directional import rotate,action_map
from fit_spatial import SOURCE
from spatial_model import byte

OUT=HERE/"identity-data";RECORD=WIDTH+60
def collect():
    f=ct.CDLL(str(HERE/"identity_data.dll")).identity_samples
    f.argtypes=[ct.c_char_p,*([ct.c_int]*4),ct.c_uint32,ct.c_int,byte];f.restype=ct.c_int
    OUT.mkdir(exist_ok=True);raw=SOURCE.read_bytes().splitlines();stats={}
    for kind,rows in [("train",raw[:8000]),("validation",raw[8000:8400])]:
        dst=OUT/(kind+".bin");tmp=dst.with_suffix(".partial");buf=np.empty((160,RECORD),np.uint8);count=0
        with tmp.open("wb") as o:
            for i,s in enumerate(rows):
                r=json.loads(s);g=r["grid"]
                n=f("".join(g).encode(),len(g[0]),len(g),r["fuel"],r["health"],int(r["geometry"][:8],16)^47521,len(buf),buf)
                assert 0<=n<=len(buf);o.write(buf[:n].tobytes());count+=n
                if (i+1)%1000==0:print(kind,i+1,count,flush=True)
        tmp.replace(dst);stats[kind]=count
    (HERE/"identity-samples.json").write_text(json.dumps(stats,indent=2),encoding="utf8")

def objective(net,arr,t,device):
    a=torch.from_numpy(arr).to(device);labels=a[:,WIDTH:].reshape(-1,5,12)
    y=labels[:,:,:8].long().transpose(1,2);m=y<3;d=labels[:,:,8].long();margin=labels[:,:,9:].float()-64
    sign,dist,viable,value=net(rotate(a[:,:WIDTH],t));sign=sign[:,action_map(t)]
    grad=F.cross_entropy(sign[m],y[m])
    score=sign.log_softmax(3)[:,:,:,0].masked_fill(~m,-1.e4)
    good=(y==0).float()
    rank=-(score.log_softmax(1)*good/good.sum(1,keepdim=True).clamp_min(1)).sum(1)
    live=(d>0)
    risk=[F.binary_cross_entropy_with_logits(viable[ live],(margin[live]>=0).float()),
          F.smooth_l1_loss(value[live],margin[live].clamp(-45,45)/30)]
    length=F.cross_entropy(dist.reshape(-1,36),(d//4).clamp(max=35).flatten())
    loss=grad+.65*rank[live].mean()+.5*length+.85*risk[0]+.35*risk[1]
    hit=(y.gather(1,score.argmax(1)[:,None]).squeeze(1)==0)[live].float().mean()
    accurate=((viable[:,:,1]>0)==(margin[:,:,1]>=0))[live].float().mean()
    return loss,[hit,accurate]

def fit(steps):
    seed=375917;torch.manual_seed(seed);torch.set_num_threads(1);rng=np.random.default_rng(seed)
    read=lambda n:np.memmap(OUT/(n+".bin"),dtype=np.uint8,mode="r").reshape(-1,RECORD)
    train=read("train");val=read("validation");labs=train[:,WIDTH:].reshape(-1,5,12)
    tight=np.flatnonzero(((labs[:,:,10]>=58)&(labs[:,:,10]<=69)).any(1))
    disagree=np.flatnonzero(((labs[:,:,10]>=64).sum(1)>=1)&((labs[:,:,10]<64).sum(1)>=2))
    probe=rng.choice(len(val),3072,replace=False);device="cuda" if torch.cuda.is_available() else "cpu"
    net=IdentityNet().to(device);parent=torch.load(HERE/"goal.pt",map_location=device,weights_only=True)
    net.body.load_state_dict({k[5:]:v for k,v in parent.items() if k.startswith("body.")})
    opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.004);history=[];best=0
    path=HERE/"identity.pt"
    for i in range(1,steps+1):
        ids=np.r_[rng.integers(len(train),size=58),rng.choice(tight,48),rng.choice(disagree,38)]
        loss,_=objective(net,np.asarray(train[ids]),int(rng.integers(8)),device)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if i in (int(.66*steps),int(.90*steps)):
            for group in opt.param_groups:group["lr"]*=.4
        if i%300==0 or i==steps:
            net.eval()
            with torch.inference_mode():
                metrics=np.mean([[float(v) for v in objective(net,np.asarray(val[b]),0,device)[1]] for b in np.array_split(probe,32)],0)
            net.train();quality=metrics.sum()
            if quality>best:
                best=quality;tmp=path.with_suffix(".partial");torch.save({k:v.cpu() for k,v in net.state_dict().items()},tmp);tmp.replace(path)
            history.append([i,metrics.tolist()]);print(i,metrics,flush=True)
            (HERE/"identity-fit.json").write_text(json.dumps(dict(steps=i,training=len(train),heldout=len(val),
                 metrics=["descending move to individual target","robust individual route viability"],history=history,
                 sha256=sha256(path.read_bytes()).hexdigest()),indent=2),encoding="utf8")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["collect","fit"]);p.add_argument("--steps",type=int,default=3000)
    a=p.parse_args();collect() if a.action=="collect" else fit(a.steps)
