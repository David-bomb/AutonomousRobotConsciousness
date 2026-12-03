"""Conservative policy improvement relative to a frozen neural imitation of the wave 4 decisions."""
from functools import lru_cache
from hashlib import sha256
import json
import numpy as np
import torch
from composed import HERE,actor,early_score,late_scores,correction
from goal_model import observed_input
from directional import rotate,action_map


def fit():
    from branch_returns import OUT
    from paired_continuations import load
    device="cuda" if torch.cuda.is_available() else "cpu";torch.manual_seed(68137);torch.set_num_threads(1)
    rng=np.random.default_rng(68137);xs=[];ms=[];ys=[]
    for p in sorted(OUT.glob("sample-*.npz")):
        with np.load(p) as z,np.load(HERE/"paired-continuations"/p.name) as b,np.load(HERE/"cloned-continuations"/p.name) as c:
            xs.append(z["x"]);ms.append(z["m"])
            ys.append(np.stack([z["terminal"],b["terminal"],c["terminal"]],-1))
    x,m,y=map(np.concatenate,(xs,ms,ys))
    use=y[:,:,-1]>=0
    net=load("clone-wave4.pt",device).train();anchor=load("clone-wave4.pt",device).requires_grad_(False).eval()
    baseline=[]
    with torch.inference_mode():
        for ix in np.array_split(np.arange(len(x)),(len(x)+127)//128):
            logits=anchor(torch.from_numpy(x[ix]).to(device))[0].cpu().numpy()
            baseline.extend(np.where(m[ix],logits,-1.e7).argmax(1))
    baseline=np.array(baseline)
    value=.72*(y[:,:,2]==1)+.16*(y[:,:,0]==1)+.12*(y[:,:,1]==1)
    difference=value-value[np.arange(len(x)),baseline,None]
    contrast=np.flatnonzero(((difference>.4)&use).any(1)|((difference<-.4)&use).any(1))
    rescue=np.flatnonzero(((difference>.5)&use).any(1))
    valid=np.flatnonzero(use.any(1));opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.012)
    for i in range(1500):
        ix=np.r_[rng.choice(valid,56),rng.choice(contrast,40),rng.choice(rescue,40)]
        t=int(rng.integers(8));img=rotate(torch.from_numpy(x[ix]).to(device),t)
        mask=torch.from_numpy(m[ix]).to(device);delta=torch.from_numpy(difference[ix]).float().to(device)
        with torch.no_grad():
            ref=anchor(img)[0][:,action_map(t)]
            proposed=(ref*.72+4.2*delta).masked_fill(~mask,-1.e7).softmax(1)
            prior=ref.masked_fill(~mask,-1.e7).softmax(1)
        q=net(img)[0][:,action_map(t)];dist=q.masked_fill(~mask,-1.e7).log_softmax(1)
        loss=-((.82*proposed+.18*prior)*dist).sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),.8);opt.step()
        if i in (950,1300):
            for g in opt.param_groups:g["lr"]*=.45
    dst=HERE/"advantage.pt";torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},dst)
    dst.with_suffix(".json").write_text(json.dumps(dict(roots=len(x),different=len(contrast),positive_over_anchor=len(rescue),
        reference=sha256((HERE/"clone-wave4.pt").read_bytes()).hexdigest(),sha256=sha256(dst.read_bytes()).hexdigest()),indent=2))


@lru_cache(4096)
@torch.inference_mode()
def change(v,pair):
    x,perm=observed_input(v,pair);inp=torch.from_numpy(x)
    old=actor("clone-wave4")(inp)[0][0].numpy()[perm];new=actor("advantage")(inp)[0][0].numpy()[perm]
    return old,new


def options():
    return [(0.,0,False)]+[(scale,limit,require_agreement) for limit in (4,15,99)
        for scale,require_agreement in [(.12,False),(.35,False),(.38,True),(.70,True)]]


def scores(v,pair,parameters):
    tail=late_scores(v,pair,1)
    if tail is not None:return correction().adjust(v,pair,tail,True),True
    q=early_score(v,pair);scale,limit,require_agreement=parameters;mask=q>-1.e5
    if scale and mask.sum()>1 and min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)<=limit:
        old,new=change(v,pair);decision=int(q.argmax())
        if not require_agreement or int(np.where(mask,old,-1.e8).argmax())==decision:
            difference=(new-new[decision])-(old-old[decision])
            q=np.where(mask,q+scale*difference.clip(-4,4),-1.e6)
    return correction().adjust(v,pair,q,False),False


if __name__=="__main__":fit()
