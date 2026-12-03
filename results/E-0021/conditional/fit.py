"""GPU-подгонка условного направления и собственный RL в штатной среде."""
import hashlib
import json
import shutil
import numpy as np
import torch
from run import OUT, Policy, append, bank, episode, evaluate, load, save, sha, weights


def diagnostic(net, blocks):
    correct = total = pairs = different = both = same_kind_pairs = 0
    for data in blocks:
        x,p,y,k,sid = data
        actions = []
        with torch.no_grad():
            for i in range(0,len(x),512):
                xx = torch.as_tensor(x[i:i+512],device="cuda",dtype=torch.float32)
                pp = torch.as_tensor(p[i:i+512],device="cuda")
                actions.extend(net(xx,pp).argmax(-1).cpu().tolist())
        actions = np.asarray(actions)
        hit = y[np.arange(len(y)),actions]
        correct += int(hit.sum())
        total += len(y)
        groups = np.r_[0,np.flatnonzero(np.diff(sid))+1,len(y)]
        for start,end in zip(groups,groups[1:]):
            ii,jj = np.triu_indices(end-start,1)
            ii,jj = ii+start,jj+start
            same = (k[ii]==k[jj]) & (k[ii]!=0)
            same_kind_pairs += int(same.sum())
            valid = same & ~np.any(y[ii]&y[jj],axis=1)
            first,other = ii[valid],jj[valid]
            pairs += len(first)
            different += int((actions[first]!=actions[other]).sum())
            both += int((hit[first]&hit[other]).sum())
    return dict(pairs=total,hits=correct,accuracy=correct/total,same_kind_pairs=same_kind_pairs,
                conflicting=pairs,different_actions=different,both_correct=both,
                both_correct_rate=both/max(1,pairs))


def supervise():
    torch.manual_seed(21102)
    rng=np.random.default_rng(21102)
    net=load("before.pt","cuda")
    opt=torch.optim.AdamW(net.turn.parameters(),lr=.001,weight_decay=.0001)
    learn,hold=[],[]
    shards=[json.loads(s) for s in (OUT/"G01d-shards.jsonl").read_text().splitlines()]
    assert len(shards)==50
    for rec in shards:
        path=OUT/f"labels-{rec['shard']:03}.npz"
        if sha(path)!=rec["sha256"]:
            raise ValueError("features changed")
        with np.load(path) as dat:
            block=tuple(dat[key] for key in ("x","p","y","k","sid"))
        (hold if rec["holdout"] else learn).append(block)
    x,p,y=(np.concatenate([b[i] for b in learn]) for i in range(3))
    del learn
    append(OUT/"G01s-direction.jsonl",dict(epoch=0,gain=1.,**diagnostic(net,hold)))
    dev=bank("dev")
    best=-1
    for epoch in range(1,13):
        order=rng.permutation(len(x))
        total=0.
        net.gain.fill_(1.)
        for i in range(0,len(x),512):
            ids=order[i:i+512]
            xx,pp,yy=[torch.as_tensor(a[ids],device="cuda",dtype=torch.float32) for a in (x,p,y)]
            lp=net(xx,pp).log_softmax(-1)
            loss=-(lp*yy).sum(-1).div(yy.sum(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=loss.item()*len(ids)
        append(OUT/"G01s-loss.jsonl",dict(epoch=epoch,ce=total/len(x),n=len(x)))
        weights(net,"G01s-latest.pt")
        print("G01s epoch",epoch,total/len(x),flush=True)
        if epoch in (6,12):
            for gain in (.5,1.):
                net.gain.fill_(gain)
                tag=f"G01s-e{epoch:02}-g{int(10*gain):02}"
                weights(net,tag+".pt")
                append(OUT/"G01s-direction.jsonl",dict(epoch=epoch,gain=gain,**diagnostic(net,hold)))
                score=evaluate(dev,load(tag+".pt"),tag)
                if score>best:
                    best=score
                    shutil.copyfile(OUT/(tag+".pt"),OUT/"supervised.pt")
                    save(OUT/"G01s-selected.json",dict(tag=tag,score=score,epoch=epoch,gain=gain,
                                                      sha256=sha(OUT/"supervised.pt")))


def digest(net):
    return hashlib.sha256(b"".join(v.detach().cpu().contiguous().numpy().tobytes()
                                   for v in net.turn.parameters())).hexdigest()


def reinforce(prefix="G02",seed=21103,start="supervised.pt",selected="frozen.pt",
              rounds=16,dev_steps=(4,8,16),policy_factory=Policy):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    train=list(bank("train").values())
    dev=bank("dev")
    ids=rng.permutation(len(train))[:rounds*10]
    net=load(start,"cuda")
    opt=torch.optim.AdamW(net.turn.parameters(),lr=.00015,weight_decay=.0001)
    best=-1
    for update in range(1,rounds+1):
        weights(net,prefix+"-current.pt")
        live=load(prefix+"-current.pt")
        xs,ps,actions,returns=[],[],[],[]
        for j in ids[(update-1)*10:update*10]:
            row,states,seq,rewards=episode(train[j],live,rng=rng,policy_factory=policy_factory)
            discounted=np.zeros(len(rewards),np.float32)
            r=0.
            for i in reversed(range(len(rewards))):
                r=rewards[i]+.99*r
                discounted[i]=r
            append(OUT/(prefix+"-train.jsonl"),dict(update=update,**row,rewards=rewards))
            xs.extend(x for x,_ in states)
            ps.extend(p for _,p in states)
            actions.extend(seq)
            returns.extend(discounted)
        x,p=np.stack(xs),np.stack(ps)
        rets=np.asarray(returns)
        adv=(rets-rets.mean())/max(1e-6,float(rets.std()))
        acts=np.asarray(actions)
        prev=digest(net)
        old=net.turn[-1].weight.detach().clone()
        reward_grad=torch.zeros_like(old)
        probe=[torch.as_tensor(z[:64],device="cuda") for z in (x,p)]
        with torch.no_grad():
            probs=(net(*probe)/.65).softmax(-1)
        opt.zero_grad(set_to_none=True)
        for i in range(0,len(x),256):
            xx,pp,aa,advantage=[torch.as_tensor(a[i:i+256],device="cuda") for a in (x,p,acts,adv)]
            lp=(net(xx,pp)/.65).log_softmax(-1)
            chosen=lp.gather(1,aa.long().unsqueeze(1)).squeeze(1)
            rl_loss=-(chosen*advantage).sum()/len(x)
            reward_grad+=torch.autograd.grad(rl_loss,net.turn[-1].weight,retain_graph=True)[0].detach()
            entropy=-(lp.exp()*lp).sum(-1)
            (rl_loss-.001*entropy.sum()/len(x)).backward()
        grad=torch.nn.utils.clip_grad_norm_(net.turn.parameters(),1.).item()
        opt.step()
        with torch.no_grad():
            delta=((net(*probe)/.65).softmax(-1)-probs).abs().max().item()
        shift=(net.turn[-1].weight.detach()-old).norm().item()
        rg=reward_grad.norm().item()
        append(OUT/(prefix+"-updates.jsonl"),dict(update=update,n=len(x),reward_only_head_grad_l2=rg,
              head_shift_l2=shift,probe_probability_delta=delta,grad_norm=grad,device=str(old.device),
              peak_bytes=torch.cuda.max_memory_allocated(),sha_before=prev,sha_after=digest(net)))
        tag=f"{prefix}-u{update:02}"
        weights(net,tag+".pt")
        if update==1 and not (old.is_cuda and prev!=digest(net) and rg>0 and shift>0 and delta>0):
            raise RuntimeError("Первое CUDA-обновление не подтвердило вклад RL")
        print(tag,len(x),shift,flush=True)
        if update in dev_steps:
            score=evaluate(dev,load(tag+".pt"),tag,policy_factory=policy_factory)
            if score>best:
                best=score
                shutil.copyfile(OUT/(tag+".pt"),OUT/selected)
                save(OUT/(prefix+"-selected.json"),dict(tag=tag,score=score,update=update,
                                                       sha256=sha(OUT/selected)))
