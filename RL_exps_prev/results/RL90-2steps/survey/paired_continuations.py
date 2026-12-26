"""Re-evaluate exactly the same legal first moves under a second learned continuation."""
import argparse
import json
from hashlib import sha256
import numpy as np
import torch
from torch.nn import functional as F
from branch_returns import start,sim,HERE,OUT,pretrained,values
from directional import rotate,action_map
from vector_policy import ActorCritic

SECOND=HERE/"paired-continuations"


def load(name,device):
    model=ActorCritic().to(device)
    model.load_state_dict(torch.load(HERE/name,map_location=device,weights_only=True))
    return model.eval()


def collect(cloned=False):
    start();sim.maps(3200,3500);torch.set_num_threads(1)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    original=pretrained(dev).eval();improved=load("clone-wave4.pt" if cloned else "branch-actor.pt",dev)
    folder=(HERE/"cloned-continuations") if cloned else SECOND
    folder.mkdir(exist_ok=True);counts=np.zeros(7,np.int64)
    if cloned:
        registration=dict(parent=sha256((HERE/"clone-wave4.pt").read_bytes()).hexdigest(),
                          roots_sha256=sha256((OUT/"registration.json").read_bytes()).hexdigest(),policy="clone alone")
        spec=folder/"registration.json"
        if spec.exists():assert json.loads(spec.read_bytes())==registration
        else:spec.write_text(json.dumps(registration,indent=2))
    for epoch,p in enumerate(sorted(OUT.glob("sample-*.npz"))):
        dst=folder/p.name
        if dst.exists():
            with np.load(dst) as b:counts+=b["counts"]
            continue
        with np.load(p) as z:
            population=len(z["x"]);sim.lib.vector_reset(population,int(z["seed"]))
            for a in z["prefix"]:
                sim.observe(population);sim.step(a)
            x,m,y=sim.observe(population);assert np.array_equal(x,z["x"]) and np.array_equal(m,z["m"])
            sim.lib.save_states();roots=z["original"].astype(np.int32);a0=z["first"].astype(np.int32)
            sim.lib.branch_states(roots,len(roots));a=a0.copy();live=np.arange(len(roots))
            result=np.full((population,8),-1,np.int8);ticks=np.zeros(len(roots),np.int32);traces=[bytearray() for _ in roots]
            while len(live):
                for k,t in zip(live,a):traces[k].append(int(t))
                status,_,used=sim.step(a);ticks[live]+=used
                ended=status!=0;done=live[ended];result[roots[done],a0[done]]=status[ended]==1
                idx=np.flatnonzero(~ended).astype(np.int32);live=live[idx]
                if not len(live):break
                sim.lib.keep_states(idx,len(idx));xx,mm,_=sim.observe(len(idx))
                second=values(improved,xx,mm,dev)
                # Both terms are action log-odds predicted solely from the current ordinary observation.
                a=second.argmax(1) if cloned else (.50*values(original,xx,mm,dev)+.50*second).argmax(1)
            initial=z["terminal"];valid=initial>=0;assert (valid==(result>=0)).all()
            excellent=(initial==1)&(result==1);possible=(initial==1)|(result==1)
            c=np.array([len(roots),ticks.sum(),(result==1).sum(),((initial!=result)&valid).sum(),
                        (excellent.any(1)&((~possible)&valid).any(1)).sum(),
                        (possible.any(1)&(~excellent&valid).any(1)).sum(), len(live)])
            counts+=c
            np.savez_compressed(dst,terminal=result,physical_steps=ticks,
                actions=np.frombuffer(b"".join(traces),np.uint8),action_sizes=np.array([len(t) for t in traces]),counts=c)
        if (epoch+1)%20==0:print(epoch+1,counts.tolist(),flush=True)
    (folder/"summary.json").write_text(json.dumps(dict(batches=180,parent=sha256((HERE/("clone-wave4.pt" if cloned else "branch-actor.pt")).read_bytes()).hexdigest(),
        branches=int(counts[0]),physical_actions=int(counts[1]),successes=int(counts[2]),
        changed_outcomes_same_first=int(counts[3]),robust_decision_contrasts=int(counts[4]),
        possible_decision_contrasts=int(counts[5])),indent=2))


def fit(steps):
    torch.manual_seed(187831);rng=np.random.default_rng(187831);torch.set_num_threads(1)
    dev="cuda" if torch.cuda.is_available() else "cpu";net=load("branch-actor.pt",dev).train()
    X=[];M=[];Y=[];A=[]
    for path in sorted(OUT.glob("sample-*.npz")):
        with np.load(path) as z,np.load(SECOND/path.name) as second:
            X.append(z["x"]);M.append(z["m"]);Y.append(np.stack([z["terminal"],second["terminal"]],2))
            A.append(z["y"])
    x,m,y,expert=map(np.concatenate,(X,M,Y,A));valid=(y[:,:,0]>=0);value=(y==1).mean(2)
    usable=np.flatnonzero(valid.any(1));different=np.flatnonzero(((value==1)&valid).any(1)&((value==0)&valid).any(1))
    opt=torch.optim.AdamW(net.parameters(),lr=.00018,weight_decay=.012)
    for i in range(steps):
        ids=np.r_[rng.choice(usable,56),rng.choice(different,80)];t=int(rng.integers(8))
        img=rotate(torch.from_numpy(x[ids]).to(dev),t)
        q=net(img)[0][:,action_map(t)];mask=torch.from_numpy(m[ids]).to(dev)
        goal=torch.from_numpy(value[ids]).float().to(dev);valid_tensor=torch.from_numpy(valid[ids]).to(dev)
        demonstrated=torch.from_numpy(expert[ids]).to(dev)
        binary=F.binary_cross_entropy_with_logits(q[valid_tensor],goal[valid_tensor])
        logp=q.masked_fill(~mask,-1.e6).log_softmax(1)
        pos=goal.square();contrast=(pos*valid_tensor).sum(1)>0
        rank=-(logp*pos*valid_tensor).sum(1)/pos.sum(1).clamp_min(1)
        demo=-(logp*demonstrated).sum(1)/demonstrated.sum(1).clamp_min(1)
        loss=binary+.65*rank[contrast].mean()+.22*demo.mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if i in (int(.65*steps),int(.85*steps)):
            for g in opt.param_groups:g["lr"]*=.45
    dst=HERE/"paired-actor.pt";torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},dst)
    dst.with_suffix(".json").write_text(json.dumps(dict(roots=len(x),robust_contrasts=len(different),steps=steps,
        sha256=sha256(dst.read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("action",choices=["collect","clone","fit"]);ap.add_argument("--steps",type=int,default=1600)
    args=ap.parse_args()
    if args.action in ("collect","clone"):collect(args.action=="clone")
    else:fit(args.steps)
