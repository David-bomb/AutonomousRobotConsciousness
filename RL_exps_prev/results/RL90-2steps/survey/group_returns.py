"""Train relative to siblings starting at the identical physical state, with only terminal rewards."""
import argparse
from hashlib import sha256
import json

import numpy as np
import torch

from branch_returns import start, sim
from paired_continuations import load
from vector_policy import HERE

OUT = HERE/"group-returns"
TEMPERATURE = .85


def trajectories(net,anchor,groups,siblings,seed,device):
    sim.lib.vector_reset(groups,seed)
    sim.lib.save_states()
    parents=np.repeat(np.arange(groups,dtype=np.int32),siblings)
    sim.lib.branch_states(parents,len(parents))
    live=np.arange(len(parents))
    returns=np.full(len(live),-2,np.int8)
    physical=np.zeros(len(live),np.int32)
    traces=[bytearray() for _ in live]
    history=[]
    with torch.inference_mode():
        while len(live):
            x,m,_=sim.observe(len(live))
            obs=torch.from_numpy(x).to(device)
            mask=torch.from_numpy(m).to(device)
            q=net(obs)[0]
            greedy=live%siblings==0
            greedy_idx=np.flatnonzero(greedy)
            if len(greedy_idx):
                q[greedy_idx]=anchor(obs[greedy_idx])[0]
            logs=(q/TEMPERATURE).masked_fill(~mask,-1.e6).log_softmax(1)
            actions=torch.multinomial(logs.exp(),1)[:,0]
            if len(greedy_idx):
                actions[greedy_idx]=logs[greedy_idx].argmax(1)
            selected=actions.cpu().numpy().astype(np.int32)
            old=logs.gather(1,actions[:,None])[:,0].cpu().numpy()
            keep=np.flatnonzero(~greedy & (m.sum(1)>1))
            if len(keep):
                history.append((x[keep],m[keep],selected[keep],old[keep],live[keep]))
            for i,a in zip(live,selected):
                traces[i].append(int(a))
            result,_,ticks=sim.step(selected)
            physical[live]+=ticks
            ended=result!=0
            returns[live[ended]]=result[ended]
            remain=np.flatnonzero(~ended).astype(np.int32)
            live=live[remain]
            if len(live):
                sim.lib.keep_states(remain,len(remain))
    assert np.isin(returns,[-1,1]).all()
    if not history:
        raise ValueError("No policy choices in the complete group")
    return tuple(np.concatenate(part) for part in zip(*history)),returns,physical,traces


def update(net,anchor,opt,batch,returns,siblings,device,rng):
    x,m,a,old,episode=batch
    outcomes=returns.reshape(-1,siblings).astype(np.float32)
    advantage=(outcomes-(outcomes.sum(1,keepdims=True)-outcomes)/(siblings-1)).ravel()[episode]
    useful=np.flatnonzero(advantage!=0)
    if not len(useful):
        return 0
    for _ in range(8):
        # Include zero-advantage states for the reference KL even when all siblings agree.
        ix=np.r_[rng.choice(useful,80),rng.integers(len(x),size=48)]
        obs=torch.from_numpy(x[ix]).to(device)
        mask=torch.from_numpy(m[ix]).to(device)
        action=torch.from_numpy(a[ix]).long().to(device)
        delta=torch.from_numpy(advantage[ix]).to(device)
        prev=torch.from_numpy(old[ix]).to(device)
        logp=(net(obs)[0]/TEMPERATURE).masked_fill(~mask,-1.e6).log_softmax(1)
        with torch.no_grad():
            ref=(anchor(obs)[0]/TEMPERATURE).masked_fill(~mask,-1.e6).log_softmax(1)
        ratio=(logp.gather(1,action[:,None])[:,0]-prev).exp()
        clipped=torch.minimum(ratio*delta,ratio.clamp(.83,1.17)*delta)
        kl=(ref.exp()*(ref-logp)).sum(1)
        loss=-clipped.mean()+.13*kl.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.55)
        opt.step()
    return len(useful)


def train(batches):
    OUT.mkdir(exist_ok=True)
    seed=162738
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng=np.random.default_rng(seed)
    start()
    sim.maps(4300,3400)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=load("clone-wave4.pt",device).train()
    anchor=load("clone-wave4.pt",device).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.000095,weight_decay=.012)
    groups,siblings=28,5
    start_hash=sha256((HERE/"clone-wave4.pt").read_bytes()).hexdigest()
    registration=dict(parent=start_hash,seed=seed,groups=groups,
        siblings=siblings,batches=batches,train=[4300,7700],teacher="actual suffix after both stations only",
        returns="physical B success +1, all failures -1",temperature=TEMPERATURE)
    plan=OUT/"registration.json"
    if plan.exists():assert json.loads(plan.read_bytes())==registration
    else:plan.write_text(json.dumps(registration,indent=2))
    totals=dict(episodes=0,actual_steps=0,early_steps=0,anchor_finishes=0,student_finishes=0,mixed_groups=0)
    checkpoint=OUT/"training-state.pt"
    first=1
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state=json.loads(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        if device=="cuda":torch.cuda.set_rng_state(state["cuda"].cpu())
        first=state["batch"]+1
        totals=state["totals"]
    log_path=OUT/"metrics.jsonl"
    if log_path.exists():
        lines=log_path.read_bytes().splitlines()[:first-1]
        assert len(lines)==first-1
        temp=log_path.with_suffix(".partial")
        temp.write_bytes(b"".join(s+b"\n" for s in lines))
        temp.replace(log_path)
    with log_path.open("a",encoding="utf8") as log:
        for i in range(first,batches+1):
            physical_seed=int(rng.integers(2**30))
            batch,rewards,ticks,traces=trajectories(net,anchor,groups,siblings,physical_seed,device)
            varied=update(net,anchor,opt,batch,rewards,siblings,device,rng)
            reward=rewards.reshape(groups,siblings)
            lengths=np.array([len(t) for t in traces],np.int32)
            metrics=dict(episodes=len(ticks),actual_steps=int(ticks.sum()),early_steps=int(lengths.sum()),
                anchor_finishes=int((reward[:,0]==1).sum()),student_finishes=int((reward[:,1:]==1).sum()),
                mixed_groups=int((reward.min(1)!=reward.max(1)).sum()))
            for k,v in metrics.items():totals[k]+=v
            target=OUT/f"batch-{i:04}.npz"
            pending=OUT/f"batch-{i:04}.pending.npz"
            np.savez_compressed(pending,seed=physical_seed,returns=rewards,
                physical_steps=ticks,action_sizes=lengths,actions=np.frombuffer(b"".join(traces),np.uint8))
            pending.replace(target)
            log.write(json.dumps(dict(batch=i,contrasted_moves=varied,**metrics))+"\n")
            log.flush()
            if i in (batches//2,batches):
                name="group-half.pt" if i!=batches else "group-final.pt"
                torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},HERE/name)
            if i in (batches*2//3,batches*5//6):
                for g in opt.param_groups:g["lr"]*=.5
            if i%10==0 or i==batches:
                temp=checkpoint.with_suffix(".partial")
                torch.save(dict(batch=i,totals=totals,model=net.state_dict(),optimizer=opt.state_dict(),
                    torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if device=="cuda" else None,
                    numpy=json.dumps(rng.bit_generator.state)),temp)
                temp.replace(checkpoint)
            if i%20==0:print(i,totals,flush=True)
    (HERE/"group-returns.json").write_text(json.dumps(dict(total=totals,hashes={n:sha256((HERE/n).read_bytes()).hexdigest()
        for n in ["group-half.pt","group-final.pt"]}),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--batches",type=int,default=160)
    train(parser.parse_args().batches)
