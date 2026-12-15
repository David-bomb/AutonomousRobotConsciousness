"""Paired physical interventions, single-policy dev evaluation, and on-policy updates."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import os
from pathlib import Path
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np
import torch
from experiment import BASE,DEV,HERE,ROOT,RUN,bank,begin,device,env,fields,get,hashed,lines,log,open_input,save,sha
from fit import stash
from policy_impl import Actor,BlindView,MOVES,Policy,load_policy,mask_for
from maze.environment import Status

def ret(success,steps):
    return float(success)*.99**(steps-1)-.1*(1-.99**steps)

def finish(scene,moves):
    success=int(scene.status is Status.SUCCESS)
    return dict(status=scene.status.name,success=success,steps=scene.steps,moves="".join(map(str,moves)),
                refuels=scene.refuels,repairs=scene.repairs,return_from_start=ret(success,scene.steps))

def raw_choice(actor,v):
    x,pair,bucket,anchor,_=actor.public.encode(v)
    mask=mask_for(pair,bucket,anchor,actor.support)
    return x,pair,mask,anchor

def episode(out,g,weights,tag,seed=None,**meta):
    torch.set_num_threads(1)
    actor=load_policy(weights)
    scene=env(out,g,tag,**meta)
    moves=[];samples=[];counts=Counter()
    rng=np.random.default_rng(seed) if seed is not None else None
    with torch.inference_mode():
        while scene.status is Status.RUNNING:
            v=BlindView.observe(scene.view)
            x,pair,mask,anchor=raw_choice(actor,v)
            if rng is None:
                move=actor(v)
                index=MOVES.index(move)
            else:
                u=rng.random()
                if all(mask):
                    probs=.9*actor.head(torch.from_numpy(x)).softmax(dim=-1)+.05
                    slot=int(u>=float(probs[0]))
                    samples.append((x,slot,probs.numpy()))
                else:
                    slot=int(mask[1])
                index=pair[slot];move=MOVES[index]
            counts["two_proposals"]+=int(pair[0]!=pair[1])
            counts["two_supported"]+=int(all(mask))
            counts["different_e41"]+=int(index!=pair[anchor])
            scene.step(move);moves.append(index)
    return dict(name=g["name"],family=g["family"],**finish(scene,moves),decisions=dict(counts)),samples

def eval_job(args):
    out,g,weights,tag=args
    return episode(out,g,weights,tag)[0]

def evaluate(stage):
    out=begin(stage)
    db=bank(out,"dev")
    weights={k:RUN/"EX-OFF"/(k+".pt") for k in ("base","bc","iql")} if stage=="EX-DEV0" else {"rl":RUN/"EX-RLT/model.pt"}
    for w in weights.values():open_input(out,w)
    tables={}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for tag,w in weights.items():
            path=out/(tag+".jsonl")
            for row in pool.map(eval_job,[(out,g,w,tag) for g in db.values()]):
                log(path,row)
            rr=lines(path)
            assert len(rr)==len(db)==100 and [r["name"] for r in rr]==list(db)
            totals=Counter();fam=Counter();stops=Counter()
            for r in rr:
                totals.update({k:r[k] for k in ("steps","success","refuels","repairs")});totals.update(r["decisions"])
                fam[r["family"]]+=r["success"];stops[r["status"]]+=1
            tables[tag]=dict(totals=totals,by_family=fam,status=stops,episodes=sha(path),weights=sha(w))
            print(tag,totals,flush=True)
    save(out/"summary.json",tables)

def branches():
    out=begin("EX-PAIR")
    db=bank(out,"train")
    cases=lines(open_input(out,RUN/"EX-BUF/witnesses.jsonl"))
    diag=set(get(open_input(out,RUN/"EX-LOCK/split.json"))["diagnostic"])
    assert len({c["name"] for c in cases})==len(cases) and all(c["name"] in diag for c in cases)
    picks=sorted(cases,key=lambda r:hashed("91005/"+r["name"]))[:80]
    weights={m:open_input(out,RUN/"EX-OFF"/(m+".pt")) for m in ("base","bc","iql")}
    totals=Counter()
    torch.set_num_threads(1)
    for c in picks:
        g=db[c["name"]]
        original=env(out,g,"prefix",id=c["id"],step=c["step"])
        for ch in c["prefix"]:original.step(MOVES[int(ch)])
        assert original.status is Status.RUNNING and (original.steps,original.fuel,original.health)==(c["step"],c["fuel"],c["health"])
        v=BlindView.observe(original.view)
        assert fields(v)==c["view_sha"]
        policies={k:load_policy(w) for k,w in weights.items()}
        pair=policies["base"].public.encode(v)[1]
        assert list(pair)==c["physical"] and pair[0]!=pair[1]
        choices={k:pair.index(MOVES.index(policies[k](v))) for k in ("bc","iql")}
        forks=[copy.deepcopy(original),copy.deepcopy(original)]
        assert forks[0]._memory is not forks[1]._memory and original._memory is not forks[0]._memory
        results=[]
        for j,scene in enumerate(forks):
            assert scene.view==original.view and scene._memory.grid==v.memory and scene.limit==original.limit
            assert (scene.steps,scene.fuel,scene.health)==(c["step"],c["fuel"],c["health"])
            log(out/f"calls-{os.getpid()}.jsonl",dict(name=g["name"],kind="cloned_branch",first=pair[j],source=c["id"],step=c["step"]))
            # A fresh public policy prevents accidental carryover across the two continuations.
            continue_with=load_policy(weights["base"])
            moves=[pair[j]];scene.step(MOVES[pair[j]])
            while scene.status is Status.RUNNING:
                action=continue_with(BlindView.observe(scene.view));moves.append(MOVES.index(action));scene.step(action)
            success=int(scene.status is Status.SUCCESS)
            results.append(dict(status=scene.status.name,success=success,steps=len(moves),suffix="".join(map(str,moves)),
                                refuels=scene.refuels-original.refuels,repairs=scene.repairs-original.repairs,reward=ret(success,len(moves))))
            assert BlindView.observe(original.view)==v
        diff=results[choices["iql"]]["reward"]-results[choices["bc"]]["reward"]
        totals.update(maps=1,disagree=int(choices["bc"]!=choices["iql"]),distinct_return=int(results[0]["reward"]!=results[1]["reward"]),
                      opposite_success=int(results[0]["success"]!=results[1]["success"]),
                      equal_success_length_diff=int(results[0]["success"]==results[1]["success"] and results[0]["steps"]!=results[1]["steps"]),
                      equal_return=int(results[0]["reward"]==results[1]["reward"]),iql_better=int(diff>0),bc_better=int(diff<0))
        log(out/"pairs.jsonl",dict(**c,choices=choices,branches=results,delta=diff))
    save(out/"summary.json",dict(eligible_maps=len(cases),totals=totals))
    print(totals,flush=True)

def rl_job(args):
    out,g,fixed,current,u,i=args
    control,_=episode(out,g,fixed,"fixed-IQL",update=u,slot=i)
    sample,data=episode(out,g,current,"sampled",np.random.SeedSequence([91007,u,i]),update=u,slot=i)
    packed=tuple(np.stack(col) for col in zip(*data)) if data else ()
    return dict(update=u,slot=i,name=g["name"],sampled=sample,control=control,
                advantage=sample["return_from_start"]-control["return_from_start"]),packed

def native_rl(stage):
    out=begin(stage);gpu=device()
    db=bank(out,"train")
    fit=sorted(get(open_input(out,RUN/"EX-LOCK/split.json"))["fit"])
    fixed=open_input(out,RUN/"EX-OFF/iql.pt")
    base=torch.load(fixed,map_location="cpu",weights_only=True)
    support=base["support"].numpy()
    head=Actor().to(gpu);head.load_state_dict(base["head"])
    opt=torch.optim.Adam(head.parameters(),lr=.001)
    first=1;current=fixed
    if stage=="EX-RLT":
        resume=torch.load(open_input(out,RUN/"EX-RLP/resume.pt"),map_location=gpu,weights_only=True)
        head.load_state_dict(resume["head"]);opt.load_state_dict(resume["optimizer"])
        first=resume["last"]+1;current=open_input(out,RUN/"EX-RLP/model.pt")
    with ProcessPoolExecutor(max_workers=2) as pool:
        for u in range(first,5 if stage=="EX-RLP" else 33):
            draw=np.random.default_rng(np.random.SeedSequence([91006,u])).choice(fit,12,replace=False)
            audit=[];err=0.;moves=0;opt.zero_grad(set_to_none=True)
            for rec,pack in pool.map(rl_job,[(out,db[str(n)],fixed,current,u,i) for i,n in enumerate(draw)]):
                log(out/"pairs.jsonl",rec)
                if not pack:continue
                x,actions,old=pack;moves+=len(actions)
                for j in range(0,len(x),256):
                    z=torch.as_tensor(x[j:j+256],device=gpu)
                    a=torch.as_tensor(actions[j:j+256],device=gpu,dtype=torch.long)
                    prob=.9*head(z).softmax(-1)+.05
                    err=max(err,float(np.abs(prob.detach().cpu().numpy()-old[j:j+256]).max()))
                    loss=-rec["advantage"]*prob.gather(1,a[:,None]).log().sum()/12
                    loss.backward()
                    audit.append((z.detach().cpu(),prob.detach().cpu()))
            before=[v.detach().clone() for v in head.parameters()]
            grad=float(torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True))
            opt.step()
            change=max((b-v.detach()).abs().max().item() for b,v in zip(before,head.parameters()))
            with torch.no_grad():
                pd=max((((.9*head(z.to(gpu)).softmax(-1)+.05).cpu()-ref).abs().max().item() for z,ref in audit),default=0.)
            current=out/f"u-{u:02}.pt";pin=stash(out,f"u-{u:02}",head,support,"learned")
            peak=torch.cuda.max_memory_reserved()
            result=dict(update=u,weight_delta=change,physical_delta=pd,gradient=grad,peak=peak,cpu_cuda=err,eligible=moves,weights=pin)
            log(out/"updates.jsonl",result);print(stage,result,flush=True)
            if peak>.85*2**30 or err>5e-5:raise ValueError("Physical probability or VRAM discrepancy")
            if stage=="EX-RLP" and min(change,pd)>1e-8 and grad>0:break
            if stage=="EX-RLP" and u==4:raise ValueError("No measurable update in four batches")
    (out/"model.pt").write_bytes(current.read_bytes())
    torch.save(dict(last=u,head=head.state_dict(),optimizer=opt.state_dict()),out/"resume.pt")
    save(out/"summary.json",dict(last=u,source=sha(fixed),weights=sha(out/"model.pt"),peak=peak))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["EX-PAIR","EX-DEV0","EX-RLP","EX-RLT","EX-DEV1"])
    stage=p.parse_args().stage
    if stage=="EX-PAIR":branches()
    elif stage.startswith("EX-DEV"):evaluate(stage)
    else:native_rl(stage)
