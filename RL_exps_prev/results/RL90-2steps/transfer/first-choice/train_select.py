"""Fit the first-service scorer on train; freeze the train-pick winner before the separate hold bank."""
from hashlib import sha256
from io import BytesIO
import argparse
import json
import os

import first_policy as pol
import numpy as np
import torch
from torch.nn import functional as F
from trials import HERE, bank, experiment, save

CONFIGS={
    "fuel-strict":[1,.60,3.5,.25],
    "fuel-mid":[1,.75,4.0,.05],
    "fuel-wide":[1,1.00,5.0,-.08],
    "mixed-small":[0,1.10,2.0,0.],
    "mixed-mid":[0,1.50,3.5,0.],
    "mixed-viability":[0,3.00,3.5,0.],
}
SEED=48371


def fit():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    collected={k:[] for k in ("x","m","y","o","a")}
    rows=bank("fit")
    for row in rows:
        assert (HERE/"fit"/(row["name"]+".json")).is_file()
        p=HERE/"samples"/(row["name"]+".npz")
        if p.is_file():
            with np.load(p) as samples:
                for k in collected:
                    collected[k].append(samples[k])
    x,m,y,o,a=(np.concatenate(collected[k]) for k in ("x","m","y","o","a"))
    assert len(x)==len(m)==len(y)==len(o)==len(a)
    special=((y[:,:,0].astype(bool)&m).any(1)&((y[:,:,0]==0)&m).any(1))
    missed=(y[np.arange(len(y)),a,0]==0)&((y[:,:,0].astype(bool)&m).any(1))
    order_conflict=o[:,0]!=o[:,1]
    probability=1.+3.*special+3.*missed+order_conflict
    probability/=probability.sum()
    net=pol.FirstHead(x.shape[-1])
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003)
    log=[]
    for tick in range(1100):
        ids=rng.choice(len(x),128,p=probability)
        xx=torch.from_numpy(x[ids].astype(np.float32))
        mm=torch.from_numpy(m[ids])
        yy=torch.from_numpy(y[ids].astype(np.float32))
        oo=torch.from_numpy(o[ids].astype(np.float32))
        act,order=net(xx,mm)
        per=F.binary_cross_entropy_with_logits(act,yy,reduction="none")[mm]
        loss=(per*torch.tensor([1.5,.7,.45,.45])).mean()+.6*F.binary_cross_entropy_with_logits(order,oo)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        if tick in (0,99,299,599,1099):
            log.append([tick+1,float(loss.detach())])
    torch.save(dict(size=x.shape[-1],state=net.state_dict()),HERE/"first-head.pt")
    save(HERE/"fit-report.json",dict(geometries=len(rows),states=len(x),features=x.shape[-1],special=int(special.sum()),
            baseline_nonviable=int(missed.sum()),only_one_service_order=int(order_conflict.sum()),seed=SEED,
            updates=1100,loss=log,weights=sha256((HERE/"first-head.pt").read_bytes()).hexdigest()))


def load_head():
    raw=(HERE/"first-head.pt").read_bytes()
    assert sha256(raw).hexdigest()==json.loads((HERE/"fit-report.json").read_bytes())["weights"]
    pack=torch.load(BytesIO(raw),map_location="cpu",weights_only=True)
    net=pol.FirstHead(pack["size"])
    net.load_state_dict(pack["state"])
    net.requires_grad_(False).eval()
    return net,pack


def pick():
    net,pack=load_head()
    experiment("pick",CONFIGS,net)
    rows=[json.loads(p.read_bytes()) for p in (HERE/"pick").glob("*.json")]
    assert len(rows)==100
    ranking={}
    for k in CONFIGS:
        counts=[(r["arms"]["base"]["outcome"]=="SUCCESS",r["arms"][k]["outcome"]=="SUCCESS") for r in rows]
        ranking[k]=dict(wins=sum(b for _,b in counts),rescued=sum(not a and b for a,b in counts),
                lost=sum(a and not b for a,b in counts),changes=sum(r["arms"][k]["changed"] for r in rows))
    winner=max(CONFIGS,key=lambda k:(ranking[k]["wins"],-ranking[k]["lost"],-ranking[k]["changes"]))
    weights=HERE/"frozen.pt"
    if not weights.is_file():
        torch.save({**pack,"config":CONFIGS[winner]},weights)
    frozen=pol.load(weights.read_bytes())
    assert frozen.config==CONFIGS[winner] and all(torch.equal(v,pack["state"][k]) for k,v in frozen.net.state_dict().items())
    seal=dict(winner=winner,config=CONFIGS[winner],base=sum(r["arms"]["base"]["outcome"]=="SUCCESS" for r in rows),
              candidates=ranking,weights=sha256(weights.read_bytes()).hexdigest(),
              policy=sha256((HERE/"first_policy.py").read_bytes()).hexdigest(),
              baseline="51b7192831575f572dcd726abd1e896213bf10cf9d2e13425c77dcf3c1bf3fb3")
    save(HERE/"freeze.json",seal)
    root=pol.RUN/"wave4"
    parent=json.loads((root/"seal.json").read_bytes())
    assert sha256((root/"seal.json").read_bytes()).hexdigest()==seal["baseline"]
    published=pol.RUN/"transfer/first-choice"
    def relative(name):
        return os.path.relpath((root/name).resolve(),published).replace("\\","/")
    registered={relative(name):h for name,h in parent["files"].items()}
    registered.update({"first_policy.py":seal["policy"],"frozen.pt":seal["weights"],
                       relative("seal.json"):seal["baseline"]})
    save(HERE/"seal.json",dict(entry="first_policy",weights="frozen.pt",pythonpath=["."],files=registered,
             extra_train={relative(k):v for k,v in parent["extra_train"].items()}))
    print(json.dumps(seal),flush=True)


def hold():
    seal=json.loads((HERE/"freeze.json").read_bytes())
    weights=(HERE/"frozen.pt").read_bytes()
    assert sha256(weights).hexdigest()==seal["weights"] and sha256((HERE/"first_policy.py").read_bytes()).hexdigest()==seal["policy"]
    ctrl=pol.load(weights)
    experiment("hold",{seal["winner"]:ctrl.config},ctrl.net)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("fit","pick","hold","all"))
    arg=parser.parse_args().mode
    for phase,func in (("fit",fit),("pick",pick),("hold",hold)):
        if arg in (phase,"all"):
            if phase=="fit" and (HERE/"fit-report.json").is_file():
                continue
            func()
