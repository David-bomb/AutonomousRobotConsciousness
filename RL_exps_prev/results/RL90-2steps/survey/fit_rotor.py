"""Learn the direction order from static local junctions, with real gauge changes as labels."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from clone_wave4 import SOURCE
from global_atlas import HERE
from rotor_policy import features,local,network,VECTORS
from maze.grid import locations,wave

STORE=HERE/"rotor-training"


def collect(count):
    STORE.mkdir(exist_ok=True)
    rows=SOURCE.read_bytes().splitlines()[:count]
    assert count%100==0 and count<=8000
    for start in range(0,count,100):
        outfile=STORE/f"{start:05}.npz"
        if outfile.exists():continue
        xs=[];ys=[];ids=[]
        for i,line in enumerate(rows[start:start+100],start):
            r=json.loads(line);g=r["grid"]
            landmarks=tuple(tuple(locations(g,k)) for k in "FR")
            goal=next(iter(locations(g,"B")))
            dist=[{p:d for p,d,_ in wave(g,points)} for points in landmarks]
            order=list(dist[0]);rng=np.random.default_rng(368001+i);rng.shuffle(order)
            taken=0
            for x,y in order:
                window=tuple(s[x-1:x+2] for s in g[y-1:y+2]);opened,legal=local(window)
                if legal.sum()<2:continue
                readings=tuple(d[x,y] for d in dist)
                for k in (0,1):
                    if readings[k]==0:continue
                    inp=features((x,y),landmarks,goal,readings,opened,legal,k)
                    nexts=[(x+int(dx),y+int(dy)) for dx,dy in VECTORS[legal]]
                    signs=[1+dist[k][q]-readings[k] for q in nexts]
                    xs.extend(inp[legal]);ys.extend(signs);ids.extend([i]*len(signs))
                taken+=1
                if taken>=16:break
        np.savez_compressed(outfile,x=np.array(xs,np.float16),y=np.array(ys,np.uint8),ids=np.array(ids,np.int16))
        if (start+100)%400==0:print(start+100,flush=True)


def fit(count,steps):
    xs=[];ys=[];ids=[]
    for i in range(0,count,100):
        with np.load(STORE/f"{i:05}.npz") as z:
            xs.append(z["x"]);ys.append(z["y"]);ids.append(z["ids"])
    x=np.concatenate(xs);y=np.concatenate(ys);ix=np.concatenate(ids)
    train=np.flatnonzero(ix%13!=0);val=np.flatnonzero(ix%13==0)
    rng=np.random.default_rng(311921);torch.manual_seed(311921);torch.set_num_threads(1)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=network().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0011)
    history=[];best=10.
    for step in range(1,steps+1):
        batch=rng.choice(train,768)
        score=model(torch.from_numpy(x[batch].astype("f4")).to(device))
        target=torch.from_numpy(y[batch].astype("i8")).to(device)
        loss=F.cross_entropy(score,target)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step in (steps//2,steps*4//5):
            for g in opt.param_groups:g["lr"]*=.45
        if step%250==0 or step==steps:
            with torch.inference_mode():
                pred=torch.cat([model(torch.from_numpy(x[z].astype("f4")).to(device)).cpu()
                                for z in np.array_split(val,max(1,(len(val)+2047)//2048))])
            actual=torch.from_numpy(y[val].astype("i8"))
            ce=float(F.cross_entropy(pred,actual));acc=float((pred.argmax(1)==actual).float().mean())
            history.append([step,ce,acc]);print(history[-1],flush=True)
            if ce<best:
                best=ce
                torch.save({k:v.cpu() for k,v in model.state_dict().items()},HERE/"rotor.pt")
    (HERE/"rotor-fit.json").write_text(json.dumps(dict(geometries=count,train=len(train),validation=len(val),metrics=history),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--count",type=int,default=2400);p.add_argument("--steps",type=int,default=1750)
    a=p.parse_args();collect(a.count);fit(a.count,a.steps)
