"""Action values from all legal first moves and actual terminal outcomes of a fixed student."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import numpy as np
import torch
from torch.nn import functional as F
import vector_rl as sim
from vector_policy import ActorCritic,HERE
from spatial_model import byte,ivec

OUT=HERE/"branch-returns"


def start():
    native=ct.CDLL(str(HERE/"vector_branches.dll"))
    for name in ["vector_add","vector_reset","vector_observe","vector_step"]:
        getattr(native,name).argtypes=getattr(sim.lib,name).argtypes
    native.save_states.argtypes=[]
    native.branch_states.argtypes=[ivec,ct.c_int];native.keep_states.argtypes=[ivec,ct.c_int]
    sim.lib=native


def pretrained(device):
    model=ActorCritic().to(device)
    model.load_state_dict(torch.load(HERE/"vector-actor.pt",map_location=device,weights_only=True))
    return model


@torch.inference_mode()
def values(model,x,m,device):
    q=model(torch.from_numpy(x).to(device))[0].cpu().numpy()
    return np.where(m,q,-1.e6)


def collect(batches, population):
    start();sim.maps(3200,3500);device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1);model=pretrained(device).eval()
    OUT.mkdir(exist_ok=True)
    record=dict(parent=sha256((HERE/"vector-actor.pt").read_bytes()).hexdigest(),training_maps=[3200,6700],
                independent_roots=population,batches=batches,continuation="frozen student to both distinct physical services, then actual teacher moves until B or physical failure")
    registration=OUT/"registration.json"
    if registration.exists():assert json.loads(registration.read_bytes())==record
    else:registration.write_text(json.dumps(record,indent=2))
    totals=np.zeros(5,np.int64)
    for epoch in range(batches):
        rng=np.random.default_rng(34173+epoch);seed=int(rng.integers(2**30));dst=OUT/f"sample-{epoch:04}.npz"
        if dst.exists():
            with np.load(dst) as z:totals+=z["counts"]
            continue
        sim.lib.vector_reset(population,seed);prefix=[]
        steps=int(rng.integers(1,44)) if epoch%6 else 0
        for _ in range(steps):
            x,m,y=sim.observe(population);q=values(model,x,m,device)
            a=q.argmax(1);use=(rng.random(len(x))<.24)&y.any(1)
            a[use]=(rng.random(y.shape)*y).argmax(1)[use]
            prefix.append(a.astype(np.uint8));sim.step(a)
        x,m,y=sim.observe(population);sim.lib.save_states()
        parents,first=np.where(m&(m.sum(1)>1)[:,None])
        roots=parents.astype(np.int32);sim.lib.branch_states(roots,len(roots))
        actions=first.copy();alive=np.arange(len(first));turn=0;lengths=np.zeros(len(first),np.int32)
        reward=np.full((population,8),-1,np.int8)
        histories=[bytearray() for _ in first]
        while len(actions):
            for j,a in zip(alive,actions):histories[j].append(int(a))
            result,_,ticks=sim.step(actions);lengths[alive]+=ticks
            dead=result!=0;ended=alive[dead]
            reward[parents[ended],first[ended]]=result[dead]==1
            survivors=np.where(~dead)[0].astype(np.int32);alive=alive[~dead]
            if not len(survivors):break
            sim.lib.keep_states(survivors,len(survivors))
            xx,mm,_=sim.observe(len(alive));actions=values(model,xx,mm,device).argmax(1)
            turn+=1
            if turn>16000:raise AssertionError("Simulation exceeded any source map step limit")
        discriminates=(reward==1).any(1)&(reward==0).any(1)
        counts=np.array([population,len(first),int((reward==1).sum()),discriminates.sum(),lengths.sum()])
        totals+=counts
        trace=np.frombuffer(b"".join(histories),dtype=np.uint8)
        np.savez_compressed(dst,x=x,m=m,y=y,terminal=reward,seed=seed,prefix=np.asarray(prefix,dtype=np.uint8),
            original=parents,first=first,physical_steps=lengths,actions=trace,
            action_sizes=np.array([len(z) for z in histories]),counts=counts)
        if (epoch+1)%10==0:print(epoch+1,totals.tolist(),flush=True)
    (OUT/"summary.json").write_text(json.dumps(dict(zip(["roots","actual_branches","physical_finishes",
        "different_outcome_roots","physical_steps"],totals.tolist())),indent=2))


def fit(steps):
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(75137);rng=np.random.default_rng(75137);torch.set_num_threads(1)
    x,m,y=[],[],[]
    for p in sorted(OUT.glob("sample-*.npz")):
        with np.load(p) as z:x.append(z["x"]);m.append(z["m"]);y.append(z["terminal"])
    x=np.concatenate(x);m=np.concatenate(m);y=np.concatenate(y)
    valid=np.flatnonzero((y>=0).any(1));contrast=np.flatnonzero((y==1).any(1)&(y==0).any(1))
    net=pretrained(device);opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
    for i in range(steps):
        ids=np.r_[rng.choice(valid,54),rng.choice(contrast,90)]
        image=torch.from_numpy(x[ids]).to(device);legal=torch.from_numpy(m[ids]).to(device)
        target=torch.from_numpy(y[ids]).to(device);known=target>=0
        q,value=net(image);pos=(target==1).float()
        classification=F.binary_cross_entropy_with_logits(q[known],target[known].float())
        logp=q.masked_fill(~legal,-1.e7).log_softmax(1)
        rows=(pos.sum(1)>0)&((target==0).any(1))
        ranking=-(logp*pos).sum(1)/pos.sum(1).clamp_min(1)
        loss=classification+.6*ranking[rows].mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if i in (int(.65*steps),int(.85*steps)):
            for group in opt.param_groups:group["lr"]*=.45
    dst=HERE/"branch-actor.pt";torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},dst)
    dst.with_suffix(".json").write_text(json.dumps(dict(root_states=len(x),contrasts=len(contrast),steps=steps,
        sha256=sha256(dst.read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["collect","fit"]);p.add_argument("--batches",type=int,default=180)
    p.add_argument("--population",type=int,default=100);p.add_argument("--steps",type=int,default=1600)
    a=p.parse_args()
    if a.action=="collect":collect(a.batches,a.population)
    else:fit(a.steps)
