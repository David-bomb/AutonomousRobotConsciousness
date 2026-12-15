"""Curriculum on observed service descent, emphasizing ambiguous physical forks in the final stage."""
import argparse
from hashlib import sha256
import json
import numpy as np
import torch
from torch.nn import functional as F
from directional import DirectionNet,rotate,action_map
from spatial_hard import raw,masks
from spatial_model import HERE,SIDE,WIDTH

def batch(net,arr,t,device):
    a=torch.from_numpy(arr).to(device);pix=a[:,:SIDE*SIDE];pix.masked_fill_(pix==7,2)
    y=a[:,WIDTH:].long();legal=y<3;z=net(rotate(a[:,:WIDTH],t))[:,action_map(t)]
    sign=F.cross_entropy(z[legal],y[legal],reduction="none")
    scores=z.log_softmax(2)[:,:,0].masked_fill(~legal,-1.e4)
    good=(y==0).float()
    rank=-(scores.log_softmax(1)*good/good.sum(1,keepdim=True).clamp_min(1)).sum(1)
    return sign.mean()+(rank*(1+.25*rank.detach().clamp(max=3))).mean(),(y.gather(1,scores.argmax(1,keepdim=True))==0).float().mean()

def main(steps):
    seed=384221;rng=np.random.default_rng(seed);torch.manual_seed(seed);torch.set_num_threads(1)
    device="cuda" if torch.cuda.is_available() else "cpu";net=DirectionNet().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.00075,weight_decay=.005)
    groups=[raw("fit"),raw("augmented")];pool=[masks(a) for a in groups];val=raw("validation")
    probes=[rng.choice(x,min(len(x),2048),replace=False) for x in masks(val)]+[rng.choice(len(val),4096,replace=False)]
    history=[];best=0.
    for i in range(1,steps+1):
        pieces=[]
        n=(28,12,12,12) if i<steps//3 else (8,22,24,10)
        for a,gr in zip(groups,pool):
            ids=np.r_[rng.integers(len(a),size=n[0]),*[rng.choice(g,size=c) for g,c in zip(gr,n[1:])]]
            pieces.append(np.asarray(a[ids]))
        loss,_=batch(net,np.concatenate(pieces),int(rng.integers(8)),device)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        if i in (int(.64*steps),int(.87*steps)):
            for group in opt.param_groups:group["lr"]*=.45
        if i%300==0 or i==steps:
            with torch.inference_mode():
                net.eval();acc=[float(np.mean([float(batch(net,np.asarray(val[b]),0,device)[1]) for b in np.array_split(g,32)])) for g in probes]
            net.train();history.append([i,acc]);quality=np.dot([.30,.35,.2,.15],acc)
            target=HERE/"direction.pt"
            if quality>best:
                best=quality;tmp=target.with_suffix(".partial")
                torch.save({k:v.cpu() for k,v in net.state_dict().items()},tmp);tmp.replace(target)
            (HERE/"direction-fit.json").write_text(json.dumps(dict(seed=seed,steps=i,history=history,
                metric="fraction of true descending neighbors selected; validation from disjoint geometries",
                weights_sha256=sha256(target.read_bytes()).hexdigest()),indent=2),encoding="utf8")
            print(i,acc,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--steps",type=int,default=3000);main(p.parse_args().steps)
