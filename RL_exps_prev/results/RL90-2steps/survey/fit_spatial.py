import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from spatial_model import HERE,WIDTH,lib,Spatial

ROOT=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
SOURCE=ROOT/"results/E-0016/sequence/spatial/large.jsonl"
FOLDER=HERE/"spatial-data"
RECORD=WIDTH+8

def collect():
    rows=[json.loads(x) for x in SOURCE.read_bytes().splitlines()]
    sets={"fit":rows[:8000],"validation":rows[8000:8400]}
    assert len({r["geometry"] for group in sets.values() for r in group})==8400
    FOLDER.mkdir(exist_ok=True)
    buffer=np.empty((128,RECORD),dtype=np.uint8)
    for role,group in sets.items():
        dst=FOLDER/(role+".bin");temp=dst.with_suffix(".tmp");total=0
        with temp.open("wb") as writer:
            for r in group:
                grid=r["grid"];seed=int(r["geometry"][:8],16)
                n=lib.sample_walks("".join(grid).encode(),len(grid[0]),len(grid),r["fuel"],r["health"],seed,len(buffer),buffer)
                assert 0<=n<=len(buffer);writer.write(buffer[:n].tobytes());total+=n
        temp.replace(dst)
        print(role,len(group),total,flush=True)
    metadata={k:{"count":len(v),"first":v[0]["name"],"last":v[-1]["name"],"bytes":(FOLDER/(k+".bin")).stat().st_size} for k,v in sets.items()}
    metadata["source"]=str(SOURCE.relative_to(ROOT));metadata["source_sha256"]=sha256(SOURCE.read_bytes()).hexdigest()
    (HERE/"spatial-samples.json").write_text(json.dumps(metadata,indent=2),encoding="utf8")

def fit(steps,batch):
    torch.manual_seed(2160317);torch.set_num_threads(1);rng=np.random.default_rng(2160317)
    device="cuda" if torch.cuda.is_available() else "cpu"
    def array(name):return np.memmap(FOLDER/(name+".bin"),mode="r",dtype=np.uint8).reshape(-1,RECORD)
    train=array("fit");valid=array("validation")
    net=Spatial().to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.006)
    validation=rng.choice(len(valid),min(len(valid),8192),replace=False)
    def loss_stats(a):
        x=torch.from_numpy(a).to(device)
        target=x[:,WIDTH:].long();mask=target!=3
        z=net(x[:,:WIDTH]);best=(target==0).float()
        # Each path metric has at least one decreasing legal action for a nonzero distance.
        gradient=F.cross_entropy(z[mask],target[mask])
        desc=z.log_softmax(-1)[:,:,0].masked_fill(~mask,-1.e4)
        ranking=-(desc.log_softmax(-1)*best/best.sum(1,keepdim=True).clamp_min(1)).sum(1).mean()
        acc=(target.gather(1,desc.argmax(1,keepdim=True))==0).float().mean()
        return gradient+.55*ranking,acc
    best=0;results=[]
    for i in range(1,steps+1):
        sample=np.asarray(train[rng.integers(len(train),size=batch)])
        loss,_=loss_stats(sample);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i in (int(steps*.72),int(steps*.90)):
            for group in opt.param_groups:group["lr"]*=.4
        if i%400==0 or i==steps:
            net.eval()
            with torch.inference_mode():
                acc=np.mean([float(loss_stats(np.asarray(valid[j]))[1]) for j in np.array_split(validation,64)])
            results.append({"step":i,"loss":float(loss.detach()),"acc":float(acc)})
            if acc>best:
                best=acc;torch.save({k:v.cpu() for k,v in net.state_dict().items()},HERE/"spatial.pt")
            (HERE/"spatial-fit.json").write_text(json.dumps(dict(seed=2160317,device=device,batch=batch,history=results,
                  train=len(train),validation=len(valid),weights_sha256=sha256((HERE/"spatial.pt").read_bytes()).hexdigest()),indent=2),encoding="utf8")
            print(results[-1],flush=True);net.train()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["collect","fit"]);p.add_argument("--steps",type=int,default=3200);p.add_argument("--batch",type=int,default=192)
    args=p.parse_args()
    if args.action=="collect":collect()
    else:fit(args.steps,args.batch)
