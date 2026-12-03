"""Own return-gradient updates in native T01 rollouts and fixed E18-dev evaluations."""
import copy
from collections import Counter
import json
import sys
import time
import numpy as np
import torch
from common87 import HERE,RUN,TRAIN,DEV,admitted,sha,read,rows,append,write,output
from policy_impl import BlindView,FieldNet,Policy,MOVES,load_policy,physical_batch
from maze.environment import Environment, Status
from maze.levels import Level


def env_for(row):
    text="\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])
    return Environment(Level.parse(text))


def trajectory(row,agent,rng=None,phase=0):
    env=env_for(row)
    commands=[]
    samples=[]
    rewards=[]
    while env.status==Status.RUNNING:
        view=BlindView.observe(env.view)
        if rng is None:
            move=agent(view)
            action=MOVES.index(move)
        else:
            inputs=agent.inputs(view)
            with torch.no_grad():
                prob=physical_batch(agent.net,[inputs],"cpu")[0].numpy().astype(float)
            prob/=prob.sum()
            action=int(rng.choice(8,p=prob))
            move=MOVES[action]
            if env.steps%8==phase:
                samples.append((inputs,action,env.steps,prob.tolist()))
        env.step(move)
        commands.append(str(action))
        reward=-.0005
        if env.status==Status.SUCCESS:
            reward+=1
        elif env.status!=Status.RUNNING:
            reward-=.25
        rewards.append(reward)
    ret=0.
    returns=np.zeros(env.steps)
    for t in reversed(range(env.steps)):
        ret=rewards[t]+.99*ret
        returns[t]=ret
    data=[(inputs,a,float(returns[t]),old) for inputs,a,t,old in samples]
    return (dict(name=row["name"],family=row["family"],moves="".join(commands),steps=env.steps,
                 refuels=env.refuels,repairs=env.repairs,status=env.status.name,
                 success=int(env.status==Status.SUCCESS)),data)


def model_at(path):
    net=FieldNet()
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net


def group_update(net,opt,items,rng,proof_path):
    advantage=np.array([v[2] for v in items],np.float32)
    advantage=(advantage-advantage.mean())/(advantage.std()+1e-8)
    order=rng.permutation(len(items))
    opt.zero_grad()
    first=order[:8]
    panel=[items[i][0] for i in first]
    with torch.no_grad():
        old=physical_batch(net,panel,"cuda").cpu().numpy()
    orig=net.output.weight.detach().clone()
    pg_grad=None
    for start in range(0,len(order),8):
        idx=order[start:start+8]
        probs=physical_batch(net,[items[i][0] for i in idx],"cuda")
        actions=torch.tensor([items[i][1] for i in idx],device="cuda")
        adv=torch.tensor(advantage[idx],device="cuda")
        logp=probs.clamp_min(1e-12).log()
        policy_loss=-(logp[torch.arange(len(idx),device="cuda"),actions]*adv).sum()/len(items)
        if start==0 and proof_path:
            reward_grad=torch.autograd.grad(policy_loss,net.output.weight,retain_graph=True)[0]
            pg_grad=float(torch.linalg.vector_norm(reward_grad))
        neg_entropy=(probs*logp).sum()/len(items)
        (policy_loss+.003*neg_entropy).backward()
    grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.))
    opt.step()
    with torch.no_grad():
        after=physical_batch(net,panel,"cuda").cpu().numpy()
    weight_delta=float((net.output.weight.detach()-orig).abs().max())
    delta=float(np.abs(after-old).max())
    if proof_path:
        np.savez_compressed(proof_path,old=old,new=after,actions=[items[i][1] for i in first],
                behavior=[items[i][3] for i in first],returns=[items[i][2] for i in first],
                advantage=advantage[first],first_grad=pg_grad)
        assert pg_grad>0 and weight_delta>0 and delta>0
    return dict(n=len(items),grad=grad,return_gradient=pg_grad,weight_delta=weight_delta,
                physical_delta=delta,peak=torch.cuda.max_memory_reserved())


def rl(pilot):
    tag="F87-RP" if pilot else "F87-RT"
    out=output(tag)
    torch.set_num_threads(1)
    rng=np.random.default_rng(87006)
    phase_rng=np.random.default_rng(87007)
    source=RUN/"F87-B/final.pt" if pilot else RUN/"F87-RP/final.pt"
    net=model_at(source).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00015)
    if not pilot:
        prev=RUN/"F87-RP"
        proof=read(prev/"result.json")
        assert proof["positive"] and proof["seconds"]<=480 and proof["peak"]<=384*1024**2
        old_state=torch.load(prev/"state.pt",map_location="cuda",weights_only=True)
        opt.load_state_dict(old_state["opt"])
        rng.bit_generator.state=read(prev/"action-rng.json")
        phase_rng.bit_generator.state=read(prev/"phase-rng.json")
    bank={r["name"]:r for r in rows(admitted(TRAIN))}
    names=read(RUN/"F87-LOCK/split.json")["rl"]
    names=names[:16] if pilot else names[16:128]
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    stats=[]
    episodes=[]
    for group in range(0,len(names),8):
        frozen=copy.deepcopy(net).cpu().eval()
        samples=[]
        for name in names[group:group+8]:
            agent=Policy(frozen)
            phase=int(phase_rng.integers(8))
            row,data=trajectory(bank[name],agent,rng,phase)
            row.update(phase=phase,retained=len(data))
            append(out/"episodes.jsonl",row)
            episodes.append(row)
            samples.extend(data)
        proof_path=out/"first.npz" if group==0 else None
        stat=group_update(net,opt,samples,phase_rng,proof_path)
        stat["group"]=group//8
        append(out/"updates.jsonl",stat)
        stats.append(stat)
        if stat["peak"]>384*1024**2:
            raise RuntimeError(f"GPU reserve exceeded: {stat['peak']}")
        torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/"final.pt")
        torch.save({"opt":opt.state_dict()},out/"state.pt")
        write(out/"action-rng.json",rng.bit_generator.state)
        write(out/"phase-rng.json",phase_rng.bit_generator.state)
    torch.cuda.synchronize()
    write(out/"result.json",dict(n=len(episodes),steps=sum(r["steps"] for r in episodes),
          finishes=sum(r["success"] for r in episodes),updates=len(stats),positive=stats[0]["physical_delta"]>0,
          peak=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-start,source=sha(source),sha=sha(out/"final.pt")))


def evaluate():
    out=output("F87-E")
    torch.set_num_threads(1)
    cases=rows(admitted(DEV))
    variants={"init":RUN/"F87-P/initial.pt","A":RUN/"F87-A/final.pt",
              "B":RUN/"F87-B/final.pt","RL":RUN/"F87-RT/final.pt"}
    write(out/"weights.json",{tag:sha(path) for tag,path in variants.items()})
    results={}
    matrix={}
    for tag,path in variants.items():
        data=[]
        for row in cases:
            result,_=trajectory(row,load_policy(path))
            append(out/(tag+".jsonl"),result)
            data.append(result)
        matrix[tag]=data
        results[tag]=dict(n=len(data),success=sum(r["success"] for r in data),
            steps=sum(r["steps"] for r in data),status=dict(Counter(r["status"] for r in data)),
            families={fam:sum(r["success"] for r in data if r["family"]==fam) for fam in sorted({r["family"] for r in data})})
    pairs={}
    for a,b in (("init","A"),("init","B"),("A","B"),("B","RL")):
        rr=list(zip(matrix[a],matrix[b]))
        pairs[a+"-"+b]=dict(gains=[x["name"] for x,y in rr if x["success"]<y["success"]],
                losses=[x["name"] for x,y in rr if x["success"]>y["success"]],
                different_tapes=sum(x["moves"]!=y["moves"] for x,y in rr))
    write(out/"result.json",dict(variants=results,paired=pairs))
    chosen=variants["RL"]
    write(HERE/"handoff.json",dict(candidate="F87-RT",weights=chosen.relative_to(HERE).as_posix(),sha=sha(chosen),
          reference="runs/F87-E/RL.jsonl",reference_sha=sha(out/"RL.jsonl"),dev_sha=sha(DEV),
          entry="policy_impl.py:load_policy",code=sha(HERE/"policy_impl.py"),scope="E18-dev only"))


if __name__=="__main__":
    if sys.argv[1]=="F87-E":
        evaluate()
    elif sys.argv[1] in ("F87-RP","F87-RT"):
        rl(sys.argv[1]=="F87-RP")
    else:
        raise ValueError(sys.argv[1])
