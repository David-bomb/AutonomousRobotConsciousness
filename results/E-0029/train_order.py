"""Подгонка ранга станции, условного хода и дальнейший совместный REINFORCE."""
import hashlib
import json
import shutil
import numpy as np
import torch
from run import DATA,INAMES,LABELS,PAD,append,bank,entries,evaluate,load,pad,save,sha,tensors,trip,weights


def blocks(split):
    shards=entries(DATA/"O01d-shards.jsonl")
    assert len(shards)==50
    result=[]
    for r in shards:
        if r["split"]!=split:
            continue
        path=DATA/f"o-labels-{r['index']:03}.npz"
        if sha(path)!=r["sha256"]:
            raise ValueError(f"{path.name} changed")
        with np.load(path) as d:
            result.append(tuple(d[k] for k in INAMES+LABELS))
    n=max(b[0].shape[1] for b in result)
    merged=[]
    for i,k in enumerate(INAMES+LABELS):
        arrays=[]
        for b in result:
            a=b[i]
            padding=[(0,0)]*a.ndim
            padding[1]=(0,n-a.shape[1])
            arrays.append(np.pad(a,padding,constant_values=PAD.get(k,0)) if a.shape[1]<n else a)
        merged.append(np.concatenate(arrays))
    return merged


def samples(data,ids):
    z=tensors((v[ids] for v in data[:6]),"cuda")
    labels=[torch.as_tensor(v[ids],device="cuda") for v in data[6:]]
    return z,labels


def teacher_losses(net,z,labels):
    cost,near_y,turn_y=labels
    pl,al,nl=net(*z)
    active=z[2]>-999
    kinds=z[4]
    target=(-.18*cost).masked_fill(~active,-10000.).softmax(-1)
    loss_p=-(target*pl.log_softmax(-1)).sum(-1).mean()
    sums=[pl.new_zeros(()) for _ in range(2)]
    counts=[pl.new_zeros(()) for _ in range(2)]
    for k in (1,2):
        m=(kinds==k)&active
        multi=m.sum(-1)>=2
        true=(-.18*cost).masked_fill(~m,-10000.).softmax(-1)
        pred=pl.masked_fill(~m,-10000.).log_softmax(-1)
        sums[0]+=(-(true*pred).sum(-1)*multi).sum()
        counts[0]+=multi.sum()
        m=kinds==k
        obs=(near_y&m).float()
        norm=obs.sum(-1,keepdim=True)
        pr=nl.masked_fill(~m,-10000.).log_softmax(-1)
        sums[1]+=(-(obs*pr).sum(-1)/norm.squeeze(-1).clamp_min(1)).sum()
        counts[1]+=(norm>0).sum()
    within,nearest=(s/c.clamp_min(1) for s,c in zip(sums,counts))
    move_labels=turn_y & (z[3]>-999)
    ncorrect=move_labels.sum(-1)
    ok=active & (ncorrect>0)
    per=-(move_labels*al.log_softmax(-1)).sum(-1)/ncorrect.clamp_min(1)
    turns=(per*ok).sum()/ok.sum().clamp_min(1)
    return loss_p,within,nearest,turns


@torch.no_grad()
def diagnose(net,hold,tag):
    metrics=dict(n=0,all_hit=0,all_regret=0.,multi=0,multi_hit=0,multi_regret=0.,
                 nearest_multi=0,nearest_multi_hit=0,addr_changed=0,nearest_improved_route_worse=0)
    for i in range(0,len(hold[0]),96):
        z,labels=samples(hold,slice(i,i+96))
        pl,_,nl=net(*z)
        pl,nl=pl.cpu().numpy(),nl.cpu().numpy()
        cost,nearest=labels[0].cpu().numpy(),labels[1].cpu().numpy()
        kinds=z[4].cpu().numpy()
        base=z[2].cpu().numpy()
        base_near=z[5].cpu().numpy()
        for row in range(len(pl)):
            active=base[row]>-999
            original=int(base[row].argmax())
            chosen=int(pl[row].argmax())
            regret=float(cost[row,chosen]-cost[row,active].min())
            metrics["n"]+=1
            metrics["all_hit"]+=regret<1.e-4
            metrics["all_regret"]+=regret
            same=active & (kinds[row]==kinds[row,original])
            if same.sum()>=2 and kinds[row,original]!=0:
                winner=int(np.where(same,pl[row],-10000.).argmax())
                gap=float(cost[row,winner]-cost[row,same].min())
                metrics["multi"]+=1
                metrics["multi_hit"]+=gap<1.e-4
                metrics["multi_regret"]+=gap
                metrics["addr_changed"]+=winner!=original
            for kind in (1,2):
                group=kinds[row]==kind
                if group.sum()>=2 and np.any(base_near[row,group]>-999):
                    pred=int(np.where(group,nl[row],-10000.).argmax())
                    prior=int(np.where(group,base_near[row],-10000.).argmax())
                    metrics["nearest_multi"]+=1
                    metrics["nearest_multi_hit"]+=int(nearest[row,pred])
                    if kind==kinds[row,original] and same.sum()>=2:
                        metrics["nearest_improved_route_worse"]+=int(nearest[row,pred] and not nearest[row,prior]
                                                                    and cost[row,winner]>cost[row,original]+1e-4)
    append("direction-diagnostics.jsonl",dict(tag=tag,**metrics))


def fit():
    torch.manual_seed(29002)
    rng=np.random.default_rng(29002)
    device="cuda"
    net=load("before.pt",device)
    opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.001,weight_decay=.0001)
    learn,hold=blocks("fit"),blocks("diagnostic")
    dev=bank("dev")
    diagnose(net,hold,"O00")
    best=-1
    for epoch in range(1,9):
        net.gain.fill_(1.)
        order=rng.permutation(len(learn[0]))
        totals=np.zeros(4)
        for i in range(0,len(order),96):
            ids=order[i:i+96]
            z,labels=samples(learn,ids)
            parts=teacher_losses(net,z,labels)
            loss=parts[0]+.5*parts[1]+.35*parts[2]+.35*parts[3]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            totals+=len(ids)*np.array([v.item() for v in parts])
        append("O01s-loss.jsonl",dict(epoch=epoch,losses=(totals/len(order)).tolist(),
                                     n=len(order),peak_bytes=torch.cuda.max_memory_allocated()))
        weights(net,"O01s-latest.pt")
        print("O01s epoch",epoch,totals/len(order),flush=True)
        if epoch in (4,8):
            for gain in (.5,1.):
                tag=f"O01s-e{epoch}-g{int(10*gain)}"
                net.gain.fill_(gain)
                weights(net,tag+".pt")
                diagnose(net,hold,tag)
                score=evaluate(dev,load(tag+".pt"),tag)
                if score>best:
                    best=score
                    shutil.copyfile(DATA/(tag+".pt"),DATA/"supervised.pt")
                    save("O01s-selected.json",dict(tag=tag,score=score,epoch=epoch,gain=gain,
                                                   sha256=sha(DATA/"supervised.pt")))


def digest(net):
    return hashlib.sha256(b"".join(v.detach().cpu().contiguous().numpy().tobytes()
                                   for v in net.parameters() if v.requires_grad)).hexdigest()


def reinforce():
    torch.manual_seed(29003)
    rng=np.random.default_rng(29003)
    cases=bank("train")
    diag={r["name"] for r in entries(DATA/"O01d-trips.jsonl") if r["split"]=="diagnostic"}
    train=[v for n,v in cases.items() if n not in diag]
    ids=rng.permutation(len(train))[:192]
    net=load("supervised.pt","cuda")
    opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.0002,weight_decay=.0001)
    best=-1
    dev=bank("dev")
    for step in range(1,17):
        weights(net,"O02-current.pt")
        live=load("O02-current.pt")
        states,returns=[],[]
        for j in ids[(step-1)*12:step*12]:
            r,h,rewards=trip(train[j],live,rng=rng)
            acc=0.
            ret=np.zeros(len(rewards),np.float32)
            for i in reversed(range(len(rewards))):
                acc=rewards[i]+.99*acc
                ret[i]=acc
            states.extend(h)
            returns.extend(ret)
            append("O02-train.jsonl",dict(update=step,**r,rewards=rewards))
        total=len(states)
        advantages=np.asarray(returns)
        advantages=(advantages-advantages.mean())/max(1e-6,float(advantages.std()))
        rank_param,turn_param=net.rank.weight,net.turn[-1].weight
        past_rank=rank_param.detach().clone()
        past_turn=turn_param.detach().clone()
        rank_grad=torch.zeros_like(past_rank)
        turn_grad=torch.zeros_like(past_turn)
        probe=tensors(pad([s[0] for s in states[:64]],INAMES),"cuda")
        with torch.no_grad():
            bp,ba,_=net(*probe)
            bp,ba=(bp/.65).softmax(-1),(ba/.65).softmax(-1)
        prev=digest(net)
        opt.zero_grad(set_to_none=True)
        for i in range(0,total,96):
            chunk=states[i:i+96]
            z=tensors(pad([s[0] for s in chunk],INAMES),"cuda")
            t=torch.as_tensor([s[1] for s in chunk],device="cuda")
            a=torch.as_tensor([s[2] for s in chunk],device="cuda")
            adv=torch.as_tensor(advantages[i:i+96],device="cuda")
            row=torch.arange(len(t),device="cuda")
            point,turn,_=net(*z)
            lp=(point/.65).log_softmax(-1)
            la=(turn/.65).log_softmax(-1)
            loss_p=-(adv*lp[row,t]).sum()/total
            loss_a=-(adv*la[row,t,a]).sum()/total
            rank_grad+=torch.autograd.grad(loss_p,rank_param,retain_graph=True)[0].detach()
            turn_grad+=torch.autograd.grad(loss_a,turn_param,retain_graph=True)[0].detach()
            ent_p=-(lp.exp()*lp).sum(-1)
            ent_a=-(la.exp()*la).sum(-1)
            entropy=ent_p+(lp.exp()*ent_a).sum(-1)
            (loss_p+loss_a-.001*entropy.sum()/total).backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.).item()
        opt.step()
        with torch.no_grad():
            ap,aa,_=net(*probe)
            dp=((ap/.65).softmax(-1)-bp).abs().max().item()
            da=((aa/.65).softmax(-1)-ba).abs().max().item()
        deltas=[(rank_param-past_rank).detach().norm().item(),(turn_param-past_turn).detach().norm().item()]
        rg,tg=rank_grad.norm().item(),turn_grad.norm().item()
        append("O02-updates.jsonl",dict(update=step,n=total,rank_reward_grad=rg,turn_reward_grad=tg,
                rank_shift=deltas[0],turn_shift=deltas[1],point_prob_delta=dp,turn_prob_delta=da,grad_norm=grad,
                device=str(rank_param.device),sha_before=prev,sha_after=digest(net),
                peak_bytes=torch.cuda.max_memory_allocated()))
        tag=f"O02-u{step:02}"
        weights(net,tag+".pt")
        if step==1 and not (rank_param.is_cuda and prev!=digest(net) and min(rg,tg,*deltas,dp,da)>0):
            raise RuntimeError("Первый CUDA-пакет не подтвердил обновление обеих голов")
        print(tag,total,rg,tg,flush=True)
        if step in (4,8,16):
            score=evaluate(dev,load(tag+".pt"),tag)
            if score>best:
                best=score
                shutil.copyfile(DATA/(tag+".pt"),DATA/"frozen.pt")
                save("O02-selected.json",dict(tag=tag,score=score,step=step,sha256=sha(DATA/"frozen.pt")))
    diagnose(load("frozen.pt","cuda"),blocks("diagnostic"),"O02-selected")
