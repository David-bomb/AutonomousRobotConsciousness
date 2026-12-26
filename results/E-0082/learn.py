"""Supervise from physical T01 forks; then optimize the terminal-return policy on fresh complete trips."""
import copy
import math
import shutil
import numpy as np
import torch
from run import (OUT,Model,Policy,load,read,save,rows,append,sha,pool,bank,split,checkpoint,dev,ride,reward)

def OP02s():
    parts=[s for s in rows(OUT/"OP02d-shards.jsonl") if s["group"]=="fit"]
    assert sum((s["names"] for s in parts),[])==split()["fit"]
    xs=[];ys=[]
    for part in parts:
        p=OUT/part["file"];assert sha(p)==part["sha256"]
        with np.load(p) as data:
            xs.append(data["x"]);ys.append(data["y"])
    x=torch.from_numpy(np.concatenate(xs));y=torch.from_numpy(np.concatenate(ys))
    assert len(y)>0
    torch.manual_seed(82002);rng=np.random.default_rng(82002)
    net=load("before.pt","cuda");best=-1
    for layer in net.head:
        if isinstance(layer,torch.nn.Linear):layer.reset_parameters()
    torch.nn.init.zeros_(net.head[-1].weight);torch.nn.init.zeros_(net.head[-1].bias)
    opt=torch.optim.AdamW(net.head.parameters(),lr=.0007,weight_decay=.0001)
    for epoch in range(1,17):
        loss_sum=0.
        for batch,ids in enumerate(np.array_split(rng.permutation(len(y)),np.arange(96,len(y),96))):
            target=y[ids].cuda();pred=net(x[ids].cuda())
            loss=(torch.nn.functional.smooth_l1_loss(pred,target[:,0],beta=.15,reduction="none")*(1+3*(target[:,1]!=0))).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.head.parameters(),1.)
            old=net.head[-1].weight.detach().clone() if epoch==1 and batch==0 else None
            opt.step();loss_sum+=loss.item()*len(ids)
            if old is not None:save("OP02s-first.json",dict(device=str(pred.device),grad=float(grad),shift=(net.head[-1].weight-old).norm().item()))
        append("OP02s-learning.jsonl",dict(epoch=epoch,samples=len(y),loss=loss_sum/len(y)))
        checkpoint(net,"OP02s-latest.pt")
    with pool() as ex:
        for tag,bias in (("OP02s-minus",-.025),("OP02s-plus",.025)):
            net.bias.fill_(bias);checkpoint(net,tag+".pt")
            sc=dev(ex,tag,tag+".pt")
            if sc>best:
                best=sc;shutil.copyfile(OUT/(tag+".pt"),OUT/"supervised.pt")
                save("OP02s-selected.json",dict(tag=tag,bias=bias,score=sc,sha256=sha(OUT/"supervised.pt")))

def paired(job):
    case,weight,seed=job
    base=ride(case,"supervised.pt","long")[0]
    row,h=ride(case,weight,"long",seed)
    return dict(**row,control=base,seed=seed,advantage=reward(row)-reward(base),sampled_return=reward(row),baseline_return=reward(base)),h
def update(net,opt,episodes,pilot):
    samples=[];advantages=[]
    for r,h in episodes:
        samples.extend(h);advantages.extend([r["advantage"]/math.sqrt(r["steps"])/len(episodes)]*len(h))
    n=len(samples)
    if n:
        x=torch.tensor(np.stack([z[0] for z in samples]),device="cuda")
        a=torch.tensor([z[1] for z in samples],dtype=torch.float32,device="cuda")
    else:
        x=torch.zeros((1,124),device="cuda");a=torch.zeros(1,device="cuda")
    adv=torch.tensor(advantages or [0.],dtype=torch.float32,device="cuda")
    probe=x[np.linspace(0,len(x)-1,min(len(x),256),dtype=int)]
    flatten=lambda m:torch.cat([p.detach().flatten() for p in m.head.parameters()])
    def back(m,o,scale):
        o.zero_grad(set_to_none=True)
        for i in range(0,len(x),192):
            sl=slice(i,i+192)
            logprob=-torch.nn.functional.binary_cross_entropy_with_logits(m(x[sl])/.18,a[sl],reduction="none")
            (-(logprob*(adv[sl]*scale)).sum()).backward()
        grad=torch.nn.utils.clip_grad_norm_(m.head.parameters(),1.)
        o.step();return float(grad)
    with torch.no_grad():
        old=flatten(net).clone();oldprob=torch.sigmoid(net(probe)/.18)
    zero_grad=zero_shift=zero_prob=None
    if pilot:
        twin=copy.deepcopy(net)
        opt0=torch.optim.AdamW(twin.head.parameters(),lr=.0004,weight_decay=.0001)
        opt0.load_state_dict(copy.deepcopy(opt.state_dict()))
        zero_grad=back(twin,opt0,0.)
    grad=back(net,opt,1.)
    with torch.no_grad():
        prob=torch.sigmoid(net(probe)/.18);new=flatten(net)
        if pilot:
            zero_shift=(new-flatten(twin)).norm().item()
            zero_prob=(prob-torch.sigmoid(twin(probe)/.18)).abs().max().item()
    return dict(device=str(new.device),n=n,nonzero=sum(r["advantage"]!=0 for r,_ in episodes),grad=grad,zero_grad=zero_grad,
                shift=(new-old).norm().item(),delta=(prob-oldprob).abs().max().item(),changed=int(((prob>.5)!=(oldprob>.5)).sum()),
                probe=len(probe) if n else 0,matched_zero_weight=zero_shift,matched_zero_prob=zero_prob,peak=torch.cuda.max_memory_reserved())
def reinforce(stage):
    start,stop=(1,2) if stage=="OP03p" else (3,16)
    torch.manual_seed(82003);names=split()["rl"];cases=bank("T01")
    weight="supervised.pt" if start==1 else "OP03p-u02.pt"
    m=load(weight,"cuda");opt=torch.optim.AdamW(m.head.parameters(),lr=.0004,weight_decay=.0001)
    if start==3:opt.load_state_dict(torch.load(OUT/"OP03p-u02-opt.pt",map_location="cuda",weights_only=True))
    best=-1 if start==1 else read("OP03-selected.json")["score"]
    with pool() as ex:
        for i in range(start,stop+1):
            jobs=[(cases[n],weight,int(np.random.SeedSequence([82003,i,j]).generate_state(1)[0])) for j,n in enumerate(names[(i-1)*16:i*16])]
            episodes=[]
            for r,h in ex.imap(paired,jobs):
                append(stage+"-train.jsonl",dict(batch=i,**r));episodes.append((r,h))
            stat=update(m,opt,episodes,i<=2);tag=f"{stage}-u{i:02}";weight=tag+".pt"
            checkpoint(m,weight);torch.save(opt.state_dict(),OUT/(tag+"-opt.pt"))
            append(stage+"-updates.jsonl",dict(batch=i,**stat));print(tag,stat["grad"],stat["delta"],flush=True)
            if i==2:
                stats=rows(OUT/"OP03p-updates.jsonl")
                assert all(z["zero_grad"]==0 for z in stats) and any(min(z[k] for k in ("grad","matched_zero_prob","matched_zero_weight","n","nonzero"))>0 for z in stats)
            if i in (2,8,16):
                sc=dev(ex,tag,weight)
                if sc>best:
                    best=sc;shutil.copyfile(OUT/weight,OUT/"frozen.pt")
                    save("OP03-selected.json",dict(tag=tag,score=sc,batch=i,sha256=sha(OUT/"frozen.pt")))
    if stop==16:
        from report import handoff
        handoff()
def OP03p():reinforce("OP03p")
def OP03():reinforce("OP03")
def OP04():
    with pool() as ex:
        for mode in ("open","short"):dev(ex,"OP04-"+mode,"frozen.pt",mode)
    from report import summarize
    summarize()
