"""Физические поездки, внешний измеритель и REINFORCE выбора команды."""
from collections import Counter
from functools import lru_cache
import sys
import time
import numpy as np
import torch
from store80 import (HERE, G05, PINS, DEV, BASELINE, MaskNet, Gate, BlindView, MOVES, Status,
                    append,end,env_for,gpu,load_net,rows,save_net,sha,split,start,write)
from sensor_policy import Actor
from maze.grid import wave

def reward(row):
    return row["success"]+.06*(row["refuels"]>0)+.06*(row["repairs"]>0)-min(.20,.001*row["steps"])


def episode(case,alternatives,gate, *, force=False,rng=None,audit=False):
    env=env_for(case)
    actions=[]
    features=[]
    samples=[]
    probabilities=[]
    conflicts=[]
    counts=Counter()
    traces=[]
    device=next(gate.parameters()).device
    # Этим полем располагает исключительно оценщик, вызываемый после env.step.
    @lru_cache(maxsize=None)
    def target_lengths(target):
        return {p:d for p,d,_ in wave(env.level.grid,[target])}
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view)
        a,b,feat,target,k=alternatives(v)
        action=a
        accepted=False
        if feat is not None:
            with torch.no_grad():
                logit=gate(torch.from_numpy(feat).to(device))
                prob=logit.sigmoid().item()
            if rng is None:
                accepted=force or logit.item()>=0
            else:
                accepted=torch.rand((),generator=rng,device=device).item()<prob
                features.append(feat)
                samples.append(float(accepted))
                probabilities.append(prob)
                conflicts.append(env.steps)
            if accepted:
                action=b
            counts["conflicts"]+=1
            counts["accepted"]+=accepted
        nv=env.step(MOVES[action])
        actions.append(str(action))
        if audit and k is not None:
            d=(v.fuel_distance,v.repair_distance)[k]
            if d is None or d<=0:
                counts["ineligible_distance"]+=1
                continue
            other=divmod(target,len(v.memory[0]))
            actual=target_lengths((other[1],other[0])).get(v.position)
            typ="nearest" if actual==d else "other"
            reduced=(nv.fuel_distance,nv.repair_distance)[k]==d-1
            counts[typ+"_steps"]+=1
            counts[typ+"_decreasing"]+=reduced
            counts[typ+"_advice_executed"]+=action==b
            counts[typ+"_advice_decreasing"]+=action==b and reduced
            if feat is not None:
                counts[typ+"_conflicts"]+=1
                counts[typ+"_accepted"]+=accepted
                traces.append([env.steps,k,target,d,actual,a,b,action,int(reduced)])
    record=dict(name=case["name"],family=case["family"],status=env.status.name,
                success=int(env.status is Status.SUCCESS),steps=env.steps,refuels=env.refuels,
                repairs=env.repairs,moves="".join(actions),metrics=dict(counts))
    if audit:
        record["conflict_trace"]=traces
    if rng is not None:
        record.update(decision_steps=conflicts,accept=samples,p_accept=probabilities)
    return record,features,samples


def train():
    tag="R01"
    clock=start(tag,dict(map_seed=8030,action_seed=8031,lr=.003,updates=24,maps_per_update=4,
                         replicates=4,gradient_clip=1.,gate_prior=sha(HERE/"G01-gate0.pt")))
    device=gpu()
    gate=load_net("gate","G01-gate0.pt",device)
    mask=load_net("mask","S01-both.pt")
    prior=torch.cat([p.detach().flatten() for p in gate.parameters()])
    opt=torch.optim.Adam(gate.parameters(),lr=.003)
    rand=torch.Generator(device=device).manual_seed(8031)
    bank=split()["rl"]
    order=np.random.default_rng(8030).permutation(len(bank))[:96].reshape(24,4)
    for u,ids in enumerate(order,1):
        inputs,actions,advantages=[],[],[]
        tr=[]
        for i in ids:
            case=bank[i]
            chooser=Actor(mask,gate)
            # У всех четырёх реплик одна неизменная функция советов; ключ — весь BlindView.
            # Случайные решения ворот и физические среды у каждой реплики собственные.
            alt=lru_cache(maxsize=1024)(chooser.alternatives)
            runs=[]
            for j in range(4):
                record,feat,samp=episode(case,alt,gate,rng=rand)
                r=reward(record)
                append(HERE/"R01-episodes.jsonl",dict(update=u,replicate=j,reward=r,**record))
                runs.append((r,feat,samp))
            rewards=[x[0] for x in runs]
            tr.append(rewards)
            for j,(r,feat,samp) in enumerate(runs):
                adv=r-(sum(rewards)-r)/3
                inputs.extend(feat);actions.extend(samp);advantages.extend([adv]*len(feat))
        norm=0.
        if inputs:
            xx=torch.from_numpy(np.stack(inputs)).to(device)
            chosen=torch.tensor(actions,device=device)
            adv=torch.tensor(advantages,device=device)
            loss=(adv*torch.nn.functional.binary_cross_entropy_with_logits(
                gate(xx),chosen,reduction="none")).sum()/16
            opt.zero_grad()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(gate.parameters(),1.).item()
            opt.step()
        save_net(gate,f"R01-u{u:02d}.pt")
        delta=(torch.cat([p.detach().flatten() for p in gate.parameters()])-prior).norm().item()
        append(HERE/"R01-updates.jsonl",dict(update=u,conflicts=len(inputs),gradient=norm,
                                          l2=delta,device=str(device),returns=tr))
        print("RL",u,len(inputs),norm,delta,flush=True)
    end(tag,clock,dict(peak=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(0)))


CONFIG={
    "initial":("S01-initial.pt","G01-gate0.pt","joint","FR",False),
    "teacher":("S01-both.pt","G01-gate0.pt","joint","FR",False),
    "force":("S01-both.pt","G01-gate0.pt","joint","FR",True),
    "unary":("S01-both.pt","G01-gate0.pt","unary","FR",False),
    "hidden":("S01-none.pt","G01-gate0.pt","joint","",False),
}
for epoch in (8,16,24):
    CONFIG[f"u{epoch:02d}"]=("S01-both.pt",f"R01-u{epoch:02d}.pt","joint","FR",False)


def evaluate(name):
    tag="D01-"+name
    m,g,head,reveal,force=CONFIG[name]
    clock=start(tag,dict(mask=m,mask_sha=sha(HERE/m),gate=g,gate_sha=sha(HERE/g),
                         head=head,reveal=reveal,force=force))
    mask=load_net("mask",m);gate=load_net("gate",g)
    bank=rows(DEV)
    assert len(bank)==len({r["name"] for r in bank})==100
    records=[]
    total=Counter()
    for case in bank:
        actor=Actor(mask,gate,head,reveal,force)
        alt=lru_cache(maxsize=256)(actor.alternatives)
        row,_,_=episode(case,alt,gate,force=force,audit=True)
        append(HERE/(tag+".jsonl"),row);records.append(row);total.update(row["metrics"])
    base={r["name"]:r for r in rows(BASELINE)}
    end(tag,clock,dict(score=sum(r["success"] for r in records),
         families={f:sum(r["success"] for r in records if r["family"]==f)
                   for f in sorted({r["family"] for r in records})},
         statuses=dict(Counter(r["status"] for r in records)),steps=sum(r["steps"] for r in records),
         metrics=total,changed_vs_G05=sum(r["moves"]!=base[r["name"]]["moves"] for r in records),
         gained_vs_G05=[r["name"] for r in records if r["success"]>base[r["name"]]["success"]],
         lost_vs_G05=[r["name"] for r in records if r["success"]<base[r["name"]]["success"]]))
    print(tag,sum(r["success"] for r in records),flush=True)

if __name__=="__main__":
    assert sha(G05)==PINS[G05]
    for arg in sys.argv[1:]:
        if arg=="R01":
            train()
        else:
            evaluate(arg)

