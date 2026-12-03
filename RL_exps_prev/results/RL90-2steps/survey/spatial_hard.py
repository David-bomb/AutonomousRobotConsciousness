"""Train the second spatial network on physically important forks and new train placements."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import numpy as np
import torch
from torch.nn import functional as F
from fit_spatial import HERE,FOLDER,SOURCE,RECORD,WIDTH
from spatial_model import Spatial,SIDE,byte

def generate():
    lib=ct.CDLL(str(HERE/"spatial_aug.dll"))
    lib.augmented_walks.argtypes=[ct.c_char_p,*([ct.c_int]*3),ct.c_uint32,ct.c_int,byte]
    lib.augmented_walks.restype=ct.c_int
    buffer=np.empty((72,RECORD),dtype=np.uint8);count=0;succeeded=0
    dst=FOLDER/"augmented.bin";tmp=dst.with_suffix(".partial")
    with tmp.open("wb") as out:
        for i,line in enumerate(SOURCE.read_bytes().splitlines()[:8000]):
            r=json.loads(line);grid=r["grid"];mapbytes="".join(grid).encode()
            for k in (4157,17723):
                n=lib.augmented_walks(mapbytes,len(grid[0]),len(grid),int(r["tier"][1:])-1,
                                      (int(r["geometry"][:8],16)^k),len(buffer),buffer)
                assert 0<=n<=len(buffer)
                succeeded+=n>0;out.write(buffer[:n].tobytes());count+=n
            if (i+1)%1000==0:print(i+1,count,flush=True)
    tmp.replace(dst)
    (HERE/"spatial-aug.json").write_text(json.dumps(dict(placements=16000,yielded=succeeded,states=count,
               source=str(SOURCE),geometry_indices=[0,8000],offsets=[4157,17723]),indent=2),encoding="utf8")

def raw(name):return np.memmap(FOLDER/(name+".bin"),mode="r",dtype=np.uint8).reshape(-1,RECORD)
def masks(a):
    s=a[:,SIDE*SIDE:WIDTH].astype(np.int16)-100
    degree=(a[:,WIDTH:]<3).sum(1)
    slack=np.where(s[:,24]==0,s[:,22],2*s[:,23]-1)-s[:,10]
    return [np.flatnonzero(s[:,12]==3),np.flatnonzero((degree>=3)&(slack<=4)),np.flatnonzero(degree>=3)]
def objective(net,block,device):
    x=torch.from_numpy(block).to(device)
    # The stock simulator replaces the A marker with an ordinary traversable cell.
    pix=x[:,:SIDE*SIDE];pix.masked_fill_(pix==7,2)
    target=x[:,WIDTH:].long();mask=target<3
    z=net(x[:,:WIDTH]);dist=F.cross_entropy(z[mask],target[mask])
    descent=z.log_softmax(2)[:,:,0].masked_fill(~mask,-1.e4)
    true=(target==0).float()
    rank=-(descent.log_softmax(1)*true/true.sum(1,keepdim=True).clamp_min(1)).sum(1).mean()
    hit=(target.gather(1,descent.argmax(1,keepdim=True))==0).float().mean()
    return dist+.85*rank,hit
def train(steps):
    torch.manual_seed(278136);torch.set_num_threads(1);rng=np.random.default_rng(278136)
    device="cuda" if torch.cuda.is_available() else "cpu";net=Spatial().to(device)
    net.load_state_dict(torch.load(HERE/"spatial.pt",map_location=device,weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.006)
    banks=[raw("fit"),raw("augmented")];pools=[masks(a) for a in banks]
    valid=raw("validation");validation=[rng.choice(g,min(2048,len(g)),replace=False) for g in masks(valid)]
    validation.append(rng.choice(len(valid),4096,replace=False))
    best=0;history=[]
    for i in range(1,steps+1):
        parts=[]
        for data,groups in zip(banks,pools):
            ids=np.concatenate([rng.integers(len(data),size=32),*[rng.choice(g,n) for g,n in zip(groups,(16,24,16))]])
            parts.append(np.asarray(data[ids]))
        loss,_=objective(net,np.concatenate(parts),device);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i in (int(.65*steps),int(.88*steps)):
            for g in opt.param_groups:g["lr"]*=.4
        if i%400==0 or i==steps:
            net.eval();acc=[]
            with torch.inference_mode():
                for ids in validation:
                    acc.append(float(np.mean([float(objective(net,np.asarray(valid[sub]),device)[1])
                                           for sub in np.array_split(ids,32)])))
            score=np.dot([.2,.35,.2,.25],acc)
            if score>best:
                best=score;target=HERE/"spatial-hard.pt";temp=target.with_suffix(".partial")
                torch.save({k:v.cpu() for k,v in net.state_dict().items()},temp);temp.replace(target)
            history.append([i,acc]);print(history[-1],flush=True)
            (HERE/"spatial-hard.json").write_text(json.dumps(dict(steps=i,seed=278136,validation=["initial","tight_fork","fork","all"],
                  history=history,best_score=best,weights_sha256=sha256((HERE/"spatial-hard.pt").read_bytes()).hexdigest()),indent=2),encoding="utf8")
            net.train()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["generate","train"]);p.add_argument("--steps",type=int,default=3200)
    a=p.parse_args()
    if a.action=="generate":generate()
    else:train(a.steps)
