"""Batched on-policy advantage learning with a physically executed training-teacher continuation."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import numpy as np
import torch
from torch.nn import functional as F
from vector_policy import ActorCritic, HERE
from fit_spatial import SOURCE
from spatial_model import WIDTH, byte, ivec

lib = ct.CDLL(str(HERE/"vector_stage.dll"))
floating = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
lib.vector_add.argtypes = [ct.c_char_p,*([ct.c_int]*4)]
lib.vector_reset.argtypes = [ct.c_int,ct.c_int]
lib.vector_observe.argtypes = [byte,byte,byte]
lib.vector_step.argtypes = [ivec,ivec,floating,ivec]
lib.vector_audit_start.argtypes = [ct.c_int]
lib.vector_audit_trace.argtypes = [ivec,ct.c_int]
lib.vector_audit_trace.restype = ct.c_int


def maps(start, count):
    records = [json.loads(x) for x in SOURCE.read_bytes().splitlines()[start:start+count]]
    for r in records:
        g=r["grid"]
        lib.vector_add("".join(g).encode(),len(g[0]),len(g),r["fuel"],r["health"])
    return records


def observe(n):
    x=np.empty((n,WIDTH), np.uint8); legal=np.empty((n,8),np.uint8); teaching=np.empty_like(legal)
    lib.vector_observe(x,legal,teaching)
    return x,legal.astype(bool),teaching.astype(bool)


def step(actions):
    n=len(actions); result=np.zeros(n,np.int32); reward=np.zeros(n,np.float32); used=np.ones(n,np.int32)
    lib.vector_step(np.ascontiguousarray(actions,dtype=np.int32),result,reward,used)
    if not np.isin(result,[-1,0,1]).all():raise ValueError("Invalid vector physics")
    return result,reward,used


def audit():
    from policy import MOVES
    from goal_model import observed_input
    from maze.environment import Environment, Status
    from maze.grid import destination
    from maze.levels import Level
    rows=maps(7000,100);rng=np.random.default_rng(9871)
    moves=0;wins=0;tails=0;checks=0
    for i,r in enumerate(rows):
        level=Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))
        env=Environment(level,health_period=2);lib.vector_audit_start(i);pair=(None,None)
        while env.status==Status.RUNNING:
            x,m,y=observe(1)
            obs,perm=observed_input(env.view,pair)
            assert np.array_equal(obs,x)
            mask=np.array([destination(env.view.window,(1,1),a) is not None for a in MOVES])
            assert np.array_equal(mask,m[0,perm])
            idx=rng.choice(np.flatnonzero(y[0] if y.any() and rng.random()<.86 else m[0]))
            terminal,_,count=step([idx]);trace=np.empty(20000,np.int32)
            n=lib.vector_audit_trace(trace,len(trace));assert n==count[0] and n>0 and perm[trace[0]]==idx
            for a in trace[:n]:
                v=env.view;pair=v.fuel_distance,v.repair_distance;env.step(MOVES[a])
            assert (terminal[0]==1)==(env.status==Status.SUCCESS)
            assert (terminal[0]==0)==(env.status==Status.RUNNING)
            moves+=n;checks+=1;tails+=int(n>1)
        wins+=env.status==Status.SUCCESS
    report=dict(maps=len(rows),physical_actions=moves,matched_decisions=checks,
                teacher_continuations=tails,successes=wins,bank=[7000,7100])
    print(report,flush=True);(HERE/"vector-audit.json").write_text(json.dumps(report,indent=2))


def train(updates, population, horizon):
    seed=874173;torch.manual_seed(seed);torch.set_num_threads(1);rng=np.random.default_rng(seed)
    maps(0,3200);lib.vector_reset(population,seed)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=ActorCritic().to(device)
    initial=torch.load(HERE/"identity.pt",map_location=device,weights_only=True)
    net.body.load_state_dict({k[5:]:v for k,v in initial.items() if k.startswith("body.")})
    opt=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.003)
    student_steps=physical=completed=success=0; log=[];recent=[]
    for update in range(updates):
        demonstration=.55*(1-min(1.,update/(updates*.65)))+.025
        rollout=[]
        for t in range(horizon):
            x,m,y=observe(population)
            with torch.inference_mode():
                logits,value=net(torch.from_numpy(x).to(device))
                probs=logits.masked_fill(~torch.from_numpy(m).to(device),-1.e8).softmax(1)
                a=torch.multinomial(probs,1)[:,0].cpu().numpy().copy()
                v=value.cpu().numpy().copy()
            taught=(rng.random(population)<demonstration)&y.any(1)
            targets=(rng.random(y.shape)*y).argmax(1);a[taught]=targets[taught]
            prior=np.log(probs.cpu().numpy()[np.arange(population),a].clip(1.e-9))
            done,r,used=step(a)
            rollout.append((x,m,y,a,prior,~taught,v,r,done!=0))
            success+=int((done==1).sum());completed+=int((done!=0).sum())
            recent.extend((done[done!=0]==1).tolist());recent=recent[-1500:]
            student_steps+=population;physical+=int(used.sum())
        with torch.inference_mode():
            next_value=net(torch.from_numpy(observe(population)[0]).to(device))[1].cpu().numpy().copy()
        advantage=np.zeros(population,np.float32);advantages=[]
        for _,_,_,_,_,_,v,r,ended in reversed(rollout):
            advantage=r+.995*(~ended)*next_value-v+.995*.93*(~ended)*advantage
            advantages.append(advantage.copy());next_value=v
        arrays=[np.concatenate(c) for c in zip(*rollout)]
        x,m,y,act,prior,sampled,value,reward,done=[torch.from_numpy(a).to(device) for a in arrays]
        adv=torch.from_numpy(np.concatenate(advantages[::-1])).to(device);returns=adv+value
        adv=(adv-adv.mean())/adv.std().clamp_min(.1)
        for batch in np.array_split(rng.permutation(len(x)),max(1,len(x)//128)):
            q,val=net(x[batch]);mask=m[batch];logp=q.masked_fill(~mask,-1.e8).log_softmax(1)
            loga=logp.gather(1,act[batch,None])[:,0];ratio=(loga-prior[batch]).exp()
            pg=-torch.minimum(ratio*adv[batch],ratio.clamp(.8,1.2)*adv[batch])
            policy=(pg*sampled[batch]).sum()/sampled[batch].sum().clamp_min(1)
            expert=y[batch];labeled=expert.any(1)
            imitation=-(logp*expert).sum(1)/expert.sum(1).clamp_min(1)
            aux=(imitation*labeled).sum()/labeled.sum().clamp_min(1)
            entropy=-(logp*logp.exp()).sum(1).mean()
            loss=policy+.45*F.smooth_l1_loss(val,returns[batch])+(1.-.55*update/updates)*aux-.015*entropy
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if update in (int(updates*.65),int(updates*.88)):
            for group in opt.param_groups:group["lr"]*=.5
        if (update+1)%20==0 or update+1==updates:
            log.append(dict(update=update+1,early_actions=student_steps,total_physical_actions=physical,
                whole_episodes=completed,physical_finishes=success,recent_success=float(np.mean(recent)),teacher_probability=demonstration))
            print(log[-1],flush=True)
            # The stopping step was fixed in advance. No development/benchmark returns choose weights.
            temp=HERE/"vector-actor.partial";torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},temp)
            target=HERE/"vector-actor.pt";temp.replace(target)
            (HERE/"vector-fit.json").write_text(json.dumps(dict(seed=seed,train=[0,3200],updates=updates,
                population=population,horizon=horizon,history=log,sha256=sha256(target.read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["audit","train"]);p.add_argument("--updates",type=int,default=320)
    p.add_argument("--population",type=int,default=80);p.add_argument("--horizon",type=int,default=12)
    a=p.parse_args()
    if a.action=="audit":audit()
    else:train(a.updates,a.population,a.horizon)
