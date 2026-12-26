import argparse
from collections import Counter
from functools import lru_cache
import multiprocessing
import os
import time
import traceback
from data import BANKS,HERE,RUNS,bank,env_for,groups,lines,log,read,save,sha
from policy_impl import BlindView,MOVES,Policy,load_net,np,torch
from maze.environment import Status
from maze.grid import wave


def setup(split):
    global ROWS
    torch.set_num_threads(1)
    ROWS={r["name"]:r for r in bank(split)}


@lru_cache(maxsize=1)
def model(path):
    return load_net(path)


def episode(row,path,mode,seed,record):
    env=env_for(row)
    actor=Policy(model(path),mode)
    rng=np.random.default_rng(seed)
    moves=[];reasons=Counter();stored={};choices=Counter()
    accepted=disagree=changed=matched=0
    @lru_cache(maxsize=128)
    def distribution(view):
        ctx,prior,actions,reason,matches=actor.encode(view)
        with torch.no_grad():
            logits=actor.net(torch.from_numpy(ctx),torch.as_tensor(prior),torch.from_numpy(actions))
            p=(logits.double()/.7).softmax(-1).numpy()
        return ctx,prior,actions,reason,matches,int(logits.argmax()),p
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view)
        ctx,p,a,reason,k,greedy,prob=distribution(v)
        reasons[reason]+=1
        accepted+=reason in ("fixed","exit")
        matched+=int(k>0)
        if a[0]!=a[1]:
            disagree+=1
        if seed is not None and a[0]!=a[1]:
            i=int(rng.choice(8,p=prob))
            if v not in stored:
                stored[v]=(ctx,p,a,prob,np.zeros(8,np.int32))
            stored[v][-1][i]+=1
        else:
            i=greedy
        changed+=i!=a[0]
        choices[(int(a[0]),i)]+=1
        moves.append(str(i));env.step(MOVES[i])
    r=dict(name=row["name"],family=row["family"],status=env.status.name,success=int(env.status is Status.SUCCESS),
           steps=env.steps,moves="".join(moves),refuels=env.refuels,repairs=env.repairs,geometry=reasons,
           accepted=accepted,proposals_disagree=int(disagree),changed=int(changed),matched=matched)
    if record:
        dist={p:d for p,d,_ in wave(env.level.grid,[env.level.goal])}
        start=dist[env.level.start];end=dist[env.position]
        r.update(d_start=start,d_end=end,reward=r["success"]+.1*float(np.clip((start-end)/max(1,start),-1,1))-.001*min(env.steps,150))
    data=tuple(np.stack(vals) for vals in zip(*stored.values())) if stored else ()
    return r,data


def worker(task):
    name,path,mode,seed=task
    if seed is None:return episode(ROWS[name],path,mode,None,False)
    control,_=episode(ROWS[name],path,"off",None,True)
    sample,data=episode(ROWS[name],path,mode,seed,True)
    return dict(control=control,sampled=sample,advantage=sample["reward"]-control["reward"],seed=seed),data


def evaluate(phase,out,pool):
    mode={"MT03U":"U","MT03L":"L","MT03S":"S","MT05S":"S","MT05U":"US","MT05X":"L"}[phase]
    source=RUNS/("MT02T/model.pt" if phase.startswith("MT03") else "MT04T/model.pt")
    data=bank("dev")
    save(out/"inputs.json",dict(source=str(source.relative_to(HERE)),weight=sha(source),mode=mode,dev=BANKS["dev"][1]))
    rr=[]
    for r,_ in pool.imap(worker,[(row["name"],source,mode,None) for row in data]):
        rr.append(r);log(out/"episodes.jsonl",r)
    save(out/"summary.json",dict(n=len(rr),success=sum(r["success"] for r in rr),episodes=sha(out/"episodes.jsonl"),
         accepted_maps=sum(r["accepted"]>0 for r in rr),different_maps=sum(r["changed"]>0 for r in rr),
         changed=sum(r["changed"] for r in rr),steps=sum(r["steps"] for r in rr),weight=sha(source),mode=mode))
    print(phase,read(out/"summary.json"),flush=True)


def train(phase,out,pool):
    rows=bank("train");_,_,indices=groups(rows)
    pilot=phase=="MT04P"
    source=RUNS/("MT02T/model.pt" if pilot else "MT04P/model.pt")
    model_gpu=load_net(source)
    torch.cuda.set_per_process_memory_fraction(.8*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    model_gpu.head.cuda()
    opt=torch.optim.Adam(model_gpu.head.parameters(),lr=.004)
    first=1
    if not pilot:
        saved=torch.load(RUNS/"MT04P/resume.pt",map_location="cuda",weights_only=True)
        first=int(saved["update"])+1
        opt.load_state_dict(saved["adam"])
    save(out/"inputs.json",dict(source=str(source.relative_to(HERE)),weight=sha(source),T01=BANKS["train"][1],
            seed=6504,first=first,limit=4 if pilot else 32))
    for u in range(first,5 if pilot else 33):
        jobs=[]
        for i in range((u-1)*16,u*16):
            seed=int(np.random.SeedSequence([6504,i,1]).generate_state(1)[0])
            jobs.append((rows[indices[i]]["name"],source,"S",seed))
        opt.zero_grad(set_to_none=True)
        panel=[];wins=0;err=0.;decisions=0;nonzero=0
        for rec,data in pool.imap(worker,jobs):
            log(out/"episodes.jsonl",dict(update=u,**rec))
            wins+=rec["sampled"]["success"]
            if not data:continue
            x,p,actions,old,counts=data
            advantage=rec["advantage"]
            decisions+=int(counts.sum())
            nonzero+=advantage!=0
            for start in range(0,len(x),128):
                sl=slice(start,start+128)
                xx,prior,aa,cc=[torch.as_tensor(z[sl],device="cuda") for z in (x,p,actions,counts)]
                lp=(model_gpu(xx,prior,aa)/.7).log_softmax(-1)
                err=max(err,float(np.abs(lp.detach().exp().cpu().numpy()-old[sl]).max()))
                (-advantage*(lp*cc).sum()/16).backward()
                if len(panel)<32:panel.append((xx[:24],prior[:24],aa[:24],lp[:24].exp().detach()))
        before=[v.detach().clone() for v in model_gpu.head.parameters()]
        gradient=float(torch.nn.utils.clip_grad_norm_(model_gpu.head.parameters(),1.,error_if_nonfinite=True))
        opt.step()
        delta=max(float((v.detach()-b).abs().max()) for v,b in zip(model_gpu.head.parameters(),before))
        with torch.no_grad():
            ds=[((model_gpu(xx,p,aa)/.7).softmax(-1)-old).abs().amax(-1) for xx,p,aa,old in panel]
            ms=torch.cat(ds) if ds else torch.zeros(1,device="cuda")
        peak=torch.cuda.max_memory_reserved()
        source=out/f"u-{u:02}.pt"
        torch.save({k:v.detach().cpu() for k,v in model_gpu.state_dict().items()},source)
        m=dict(update=u,success=wins,gradient=gradient,weight_delta=delta,changed_prob=int((ms>1e-8).sum()),
            max_probability_delta=float(ms.max()),peak=peak,decisions=decisions,nonzero=nonzero,
            cpu_cuda_probability_diff=err,weights=sha(source))
        log(out/"updates.jsonl",m);print(phase,u,m,flush=True)
        if peak>.8*1024**3 or err>5e-5:raise RuntimeError("Physical head diagnostic failed")
        if pilot and min(gradient,delta,float(ms.max()))>0:break
        if pilot and u==4:raise RuntimeError("Four pilot batches without effective reward gradient")
    (out/"model.pt").write_bytes(source.read_bytes())
    torch.save(dict(update=u,adam=opt.state_dict()),out/"resume.pt")
    save(out/"summary.json",dict(last=u,weights=sha(out/"model.pt"),peak=peak,episodes=sha(out/"episodes.jsonl")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("MT03U","MT03L","MT03S","MT04P","MT04T","MT05S","MT05U","MT05X"))
    phase=p.parse_args().phase
    out=RUNS/phase;out.mkdir(exist_ok=False)
    try:
        train_phase=phase.startswith("MT04")
        with multiprocessing.get_context("spawn").Pool(2,initializer=setup,initargs=("train" if train_phase else "dev",)) as pool:
            if train_phase:train(phase,out,pool)
            else:evaluate(phase,out,pool)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
