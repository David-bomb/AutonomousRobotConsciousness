"""Learn on many fresh feasible placements of A, B, F, R and starting stocks on train layouts."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import numpy as np
import torch
from torch.nn import functional as F
from opening_model import OpeningNet,HERE
from goal_model import WIDTH
from spatial_model import byte,ivec
from directional import rotate,action_map
from fit_spatial import SOURCE

OUT=HERE/"opening-data";RECORD=WIDTH+32


def collect():
    OUT.mkdir(exist_ok=True)
    fn=ct.CDLL(str(HERE/"opening_data.dll")).opening_samples
    fn.argtypes=[ct.c_char_p,*([ct.c_int]*3),ct.c_uint32,ct.c_int,ct.c_int,byte,ivec];fn.restype=ct.c_int
    data=SOURCE.read_bytes().splitlines();stats={}
    for key,left,right,placements in [("train",0,4800,64),("check",8000,8200,32)]:
        buffer=np.empty((placements*5,RECORD),np.uint8);got=np.zeros(1,np.int32)
        count=accepted=0;dst=OUT/(key+".bin")
        with dst.with_suffix(".partial").open("wb") as f:
            for i,line in enumerate(data[left:right]):
                r=json.loads(line);g=r["grid"]
                n=fn("".join(g).encode(),len(g[0]),len(g),int(r["tier"][1:])-1,int(r["geometry"][:8],16)^156171,
                     placements,len(buffer),buffer,got)
                assert 0<=n<=len(buffer) and 0<=got[0]<=placements
                f.write(buffer[:n].tobytes());count+=n;accepted+=int(got[0])
                if (i+1)%500==0:print(key,i+1,count,accepted,flush=True)
        dst.with_suffix(".partial").replace(dst)
        stats[key]=dict(source_indices=[left,right],fresh_placements=accepted,states=count)
    (HERE/"opening-samples.json").write_text(json.dumps(stats,indent=2))


def objective(net,batch,t,device):
    raw=torch.from_numpy(batch).to(device);labels=raw[:,WIDTH:].reshape(-1,8,4).long()
    q=net(rotate(raw[:,:WIDTH],t))[:,action_map(t)];legal=labels[:,:,2]!=255
    gradients=sum(F.cross_entropy(q[:,:,3*k:3*k+3][legal],labels[:,:,index][legal])
                  for k,index in [(0,0),(1,1),(2,3)])
    regret=labels[:,:,2];arrive=regret<200;correct=regret==0;near=regret<=2
    tasks=sum(F.binary_cross_entropy_with_logits(q[:,:,i][legal],y[legal].float()) for i,y in [(9,arrive),(10,correct),(11,near)])
    prefs=q[:,:,10].masked_fill(~legal,-1.e6);ce=-(prefs.log_softmax(1)*correct).sum(1)/correct.sum(1).clamp_min(1)
    route=correct.any(1);loss=gradients*.55+tasks*.85+ce[route].mean()*.7
    score=q[:,:,:3].softmax(2)[:,:,0].masked_fill(~legal,-1.e6)
    return loss,[(labels[:,:,0].gather(1,score.argmax(1)[:,None])==0).float().mean(),
                 correct.gather(1,prefs.argmax(1)[:,None])[route].float().mean()]


def fit(steps):
    read=lambda k:np.memmap(OUT/(k+".bin"),mode="r",dtype=np.uint8).reshape(-1,RECORD)
    data=read("train");val=read("check")
    rng=np.random.default_rng(41841);torch.manual_seed(41841);torch.set_num_threads(1)
    aux=data[:,WIDTH-26:WIDTH].astype(np.int16)-100;labels=data[:,WIDTH:].reshape(-1,8,4)
    tight=np.flatnonzero((aux[:,22]-aux[:,10]<=4)&((labels[:,:,2]<255).sum(1)>2))
    danger=np.flatnonzero((labels[:,:,2]==200).any(1)&(labels[:,:,2]==0).any(1))
    initial=np.flatnonzero(aux[:,12]==3);probe=rng.choice(len(val),4096,replace=False)
    device="cuda" if torch.cuda.is_available() else "cpu";net=OpeningNet().to(device)
    parent=torch.load(HERE/"identity.pt",map_location=device,weights_only=True)
    net.body.load_state_dict({k[5:]:v for k,v in parent.items() if k.startswith("body.")})
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.007);history=[];best=0
    for i in range(1,steps+1):
        idx=np.r_[rng.integers(len(data),size=48),rng.choice(tight,36),rng.choice(danger,32),rng.choice(initial,28)]
        loss,_=objective(net,np.asarray(data[idx]),int(rng.integers(8)),device)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if i in (int(steps*.66),int(steps*.88)):
            for g in opt.param_groups:g["lr"]*=.45
        if i%300==0 or i==steps:
            with torch.inference_mode():
                metrics=np.mean([[float(v) for v in objective(net,np.asarray(val[b]),0,device)[1]] for b in np.array_split(probe,32)],0)
            history.append([i,metrics.tolist()]);print(history[-1],flush=True)
            if metrics.sum()>best:
                best=metrics.sum();torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},HERE/"opening.pt")
    (HERE/"opening-fit.json").write_text(json.dumps(dict(history=history,metrics=["fuel descent","least full-map cost"],
        train=len(data),holdout=len(val),sha256=sha256((HERE/"opening.pt").read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("action",choices=["collect","fit"]);ap.add_argument("--steps",type=int,default=3600)
    args=ap.parse_args()
    if args.action=="collect":collect()
    else:fit(args.steps)
