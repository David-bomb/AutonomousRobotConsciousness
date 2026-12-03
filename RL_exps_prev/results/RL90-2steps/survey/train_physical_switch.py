"""Learn by testing alternative first actions and finishing each branch with frozen wave 4."""
import argparse
from hashlib import sha256
import json
import numpy as np
import torch
from torch.nn import functional as F
from physical_switch import HERE,MOVES,Switch,candidates,wave
from rescue_train import clone
from fit_spatial import SOURCE
from runtime import env_for,Status

OUT=HERE/"physical-switch-data"


def simulate(row,folder):
    dst=folder/(row["name"]+".npz");receipt=dst.with_suffix(".json")
    if dst.exists() and receipt.exists():return json.loads(receipt.read_bytes())["counts"]
    env=env_for(row);pair=(None,None);acts=bytearray();forks=[]
    while env.status==Status.RUNNING:
        v=env.view;a,is_late=wave(v,pair)
        if not is_late:
            q,m,x,alts=candidates(v,pair);assert a==int(q.argmax())
            if alts:
                urgency=min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
                forks.append((env.steps,clone(env),pair,x,m,alts,a,urgency))
        acts.append(a);pair=v.fuel_distance,v.repair_distance;env.step(MOVES[a])
    win=env.status==Status.SUCCESS;logs=[];X=[];M=[];Y=[]
    if forks:
        choices=[forks[0],min(forks,key=lambda z:z[-1]),forks[-1],forks[len(forks)//2]]
        selected={z[0]:z for z in choices[:2 if win else 4]}
        for pos,original,past,x,mask,alternatives,prior,_ in selected.values():
            y=np.full(8,-1,dtype=np.int8);y[prior]=int(win)
            for alternate in alternatives[:2 if win else 3]:
                b=clone(original);pr=past;log=bytearray(acts[:pos]);a=alternate
                while b.status==Status.RUNNING:
                    v=b.view;pr=v.fuel_distance,v.repair_distance;b.step(MOVES[a]);log.append(a)
                    if b.status==Status.RUNNING:a=wave(b.view,pr)[0]
                y[alternate]=int(b.status==Status.SUCCESS)
                logs.append(dict(step=pos,base=prior,alternate=alternate,outcome=b.status.name,actions=log.hex()))
            X.append(x.astype("f2"));M.append(mask);Y.append(y)
    differs=sum((y==0).any() and (y==1).any() for y in Y)
    counts=[1,int(win),len(logs),len(Y),int(differs),int(not win and differs>0)]
    receipt.write_text(json.dumps(dict(geometry=row["geometry"],counts=counts,reference=env.status.name,
        actions=acts.hex(),branches=logs),separators=(",",":")),encoding="utf8")
    np.savez_compressed(dst,x=X,m=M,y=Y)
    return counts


def collect(start,count):
    assert 0<=start and start+count<=8000
    rows=SOURCE.read_bytes().splitlines()[start:start+count];folder=OUT/f"{start}-{count}"
    folder.mkdir(exist_ok=True,parents=True);counts=np.zeros(6,np.int64)
    for j,b in enumerate(rows,1):
        counts+=simulate(json.loads(b),folder)
        if j%25==0:print(j,counts.tolist(),flush=True)
    (folder/"summary.json").write_text(json.dumps(dict(zip(["maps","reference","branches","forks","contrasts","rescued"],counts.tolist())),indent=2))


def fit():
    X=[];M=[];Y=[]
    for summary in sorted(OUT.glob("*/summary.json")):
        for f in sorted(summary.parent.glob("*.npz")):
            with np.load(f) as z:
                if len(z["x"]):X.extend(z["x"]);M.extend(z["m"]);Y.extend(z["y"])
    torch.manual_seed(23979);torch.set_num_threads(1);x=torch.from_numpy(np.stack(X)).float()
    m=torch.from_numpy(np.stack(M));y=torch.from_numpy(np.stack(Y)).float();net=Switch(x.shape[-1])
    opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.014)
    contrasts=torch.where((y==0).any(1)&(y==1).any(1))[0]
    initial=x[:,:,0].masked_fill(~m,-1.e6)
    ids0=initial.argmax(1)
    rescued=torch.where((y.gather(1,ids0[:,None])[:,0]==0)&(y==1).any(1))[0]
    assert len(rescued) and len(contrasts)
    for i in range(550):
        ids=torch.cat([torch.randint(len(x),(36,)),contrasts[torch.randint(len(contrasts),(36,))],
                       rescued[torch.randint(len(rescued),(24,))]])
        q=net(x[ids],m[ids]);valid=y[ids]>=0;reward=y[ids].clamp_min(0);positive=reward.sum(1)>0
        loss=F.binary_cross_entropy_with_logits(q[valid],y[ids][valid])
        rank=-(q.masked_fill(~valid,-1.e6).log_softmax(1)*reward).sum(1)/reward.sum(1).clamp_min(1)
        loss=loss+.5*rank[positive].mean()+.018*q[m[ids]].square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    p=HERE/"physical-switch.pt";torch.save(dict(dim=x.shape[-1],state=net.state_dict()),p)
    p.with_suffix(".json").write_text(json.dumps(dict(forks=len(x),contrasts=len(contrasts),rescued=len(rescued),
        sha256=sha256(p.read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("action",choices=["collect","fit"])
    ap.add_argument("--start",type=int,default=2500);ap.add_argument("--count",type=int,default=400)
    a=ap.parse_args()
    if a.action=="collect":collect(a.start,a.count)
    else:fit()
