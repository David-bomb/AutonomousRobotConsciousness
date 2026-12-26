import argparse
import math
import multiprocessing
import time
import traceback
from engine import (HERE,OLD,RUNS,WIT_HASH,base,c,collect,log,np,pp,read,save,
                    serial_order,setup,sha,torch)


def optimize(actor,critic,adam,episodes,rng):
    data,aux=pp.dataset(episodes,critic)
    priv,actions,old,adv,target,weight,prev=aux
    probs=weight.cpu().numpy().astype(np.float64)
    probs/=probs.sum()
    panel=torch.arange(min(128,len(adv)),device="cuda")
    old_weight=actor.turn[0].weight.detach().clone()
    with torch.no_grad():
        before=(actor(*pp.minibatch(data,panel))[0]/c.TEMP).softmax(-1)
        err=0.
        lperr=0.
        for start in range(0,len(adv),128):
            ids=torch.arange(start,min(start+128,len(adv)),device="cuda")
            lp=(actor(*pp.minibatch(data,ids))[0]/c.TEMP).log_softmax(-1)
            err=max(err,float((lp.exp()-prev[ids]).abs().max()))
            lperr=max(lperr,float((lp.gather(1,actions[ids,None]).squeeze(1)-old[ids]).abs().max()))
    indices=[]
    gnorm=0.
    for _ in range(2):
        chosen=rng.choice(len(adv),size=512,p=probs,replace=True)
        indices.append(chosen.tolist())
        for group in np.split(chosen,4):
            ids=torch.as_tensor(group,device="cuda")
            logits=actor(*pp.minibatch(data,ids))[0]
            lp=(logits/c.TEMP).log_softmax(-1)
            picked=lp.gather(1,actions[ids,None]).squeeze(1)
            ratio=(picked-old[ids]).exp()
            pg=-torch.minimum(ratio*adv[ids],ratio.clamp(.85,1.15)*adv[ids]).mean()
            value=(critic(priv[ids]).squeeze(-1)-target[ids]).square().mean()
            entropy=-(lp.exp()*lp).sum(-1).mean()
            if not gnorm:
                gnorm=float(torch.autograd.grad(pg,actor.turn[0].weight,retain_graph=True)[0].norm())
            adam.zero_grad(set_to_none=True)
            (pg+.5*value-.003*entropy).backward()
            torch.nn.utils.clip_grad_norm_(list(actor.parameters())+list(critic.parameters()),.8,error_if_nonfinite=True)
            adam.step()
    with torch.no_grad():
        after=(actor(*pp.minibatch(data,panel))[0]/c.TEMP).softmax(-1)
        delta=(after-before).abs().amax(-1)
        changed=int((delta>1e-7).sum())
        panel_argmax=int((after.argmax(-1)!=before.argmax(-1)).sum())
    return dict(cpu_cuda_prob=err,cpu_cuda_logp=lperr,gradient=gnorm,
        weight_delta=float((actor.turn[0].weight.detach()-old_weight).norm()),changed=changed,panel=len(panel),
        changed_argmax=panel_argmax,retained=len(adv),peak=torch.cuda.max_memory_reserved(),
        adam_steps=int(adam.state[actor.turn[0].weight]["step"]),indices=indices)


def run(phase,workers):
    if phase!="RV02R1":
        raise ValueError("Registered recovery only")
    arm="R"
    pilot=phase.startswith("RV01")
    out=RUNS/phase
    out.mkdir(parents=True,exist_ok=False)
    try:
        lock=read(HERE/"code-lock.json")
        for file,h in lock.items():
            if sha(HERE/file)!=h:
                raise ValueError(f"{file} changed")
        for file,h in read(HERE/"recovery-lock.json").items():
            if sha(HERE/file)!=h:
                raise ValueError(f"Recovery code {file} changed")
        if read(RUNS/"RV00/summary.json")["exact_g05"]!=100:
            raise RuntimeError("Initial policy mismatch")
        n=1 if pilot else read(HERE/"budget.json")["N"]
        if not pilot and read(RUNS/"RV01X/summary.json")["matches"]!=32:
            raise RuntimeError("Missing pilot replay")
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.6*1024**3/torch.cuda.get_device_properties(0).total_memory)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.reset_peak_memory_stats()
        source=RUNS/"RV02R/u-0096/actor.pt"
        actor=base.load_net(source).cuda().train()
        torch.manual_seed(5504)
        critic=pp.Critic().cuda()
        adam=torch.optim.Adam([dict(params=actor.parameters(),lr=.0001),dict(params=critic.parameters(),lr=.0007)])
        rng=np.random.default_rng(5503)
        names=serial_order()
        if not pilot:
            prior=source.parent
            meta=read(prior/"metrics.json")
            assert sha(source)==meta["actor_sha256"] and sha(prior/"resume.pt")==meta["resume_sha256"]
            assert meta==c.lines(RUNS/"RV02R/updates.jsonl")[-1] and meta["update"]==96
            assert sha(prior/"indices.json")==meta["indices_sha256"] and sha(prior/"episodes.jsonl")==meta["episodes_sha256"]
            state=torch.load(prior/"resume.pt",map_location="cuda",weights_only=True)
            assert state["update"]==96 and state["next_name"]==names[96*16]
            adam.load_state_dict(state["adam"])
            critic.load_state_dict(state["critic"])
            rng.bit_generator.state=state["rng"]
            assert int(adam.state[actor.turn[0].weight]["step"])==768
        save(out/"inputs.json",dict(phase=phase,workers=workers,source=sha(source),N=n,
            started=time.time(),T01=c.BANKS["train"][1],witness=WIT_HASH,lock=lock))
        with multiprocessing.get_context("spawn").Pool(workers,initializer=setup,initargs=("train",)) as pool:
            # Spawn initialization and map parsing are shared fixed costs, outside the timed pilot.
            pool.map(worker_ready,range(workers*3))
            for u in range(97,n+1):
                begin=time.monotonic()
                stage=0 if pilot else (u-1)//(n//4)
                root=out/f"u-{u:04}"
                root.mkdir()
                tasks=[]
                for j in range((u-1)*16,u*16):
                    fraction=(.875,.625,.375,0.)[stage] if arm=="R" and j%4 else 0.
                    tasks.append((names[j],source,j,fraction))
                episodes=[]
                for row,raw in pool.imap(collect,tasks,chunksize=1):
                    log(root/"episodes.jsonl",row)
                    episodes.append((row,raw))
                collected=time.monotonic()-begin
                torch.cuda.synchronize()
                launch=time.monotonic()
                m=optimize(actor,critic,adam,episodes,rng)
                torch.cuda.synchronize()
                span=time.monotonic()-launch
                save(root/"indices.json",m.pop("indices"))
                source=root/"actor.pt"
                torch.save({k:v.detach().cpu() for k,v in actor.state_dict().items()},source)
                torch.save(dict(adam=adam.state_dict(),critic=critic.state_dict(),rng=rng.bit_generator.state,
                                update=u,next_name=names[u*16]),root/"resume.pt")
                rows=[r for r,_ in episodes]
                m.update(update=u,arm=arm,stage=stage,success=sum(r["success"] for r in rows),
                    prefix=sum(len(r["prefix"]) for r in rows),tail=sum(r["steps"] for r in rows),
                    collection_s=collected,optimizer_s=span,active_s=collected+span,
                    episodes_sha256=sha(root/"episodes.jsonl"),actor_sha256=sha(source),resume_sha256=sha(root/"resume.pt"),
                    indices_sha256=sha(root/"indices.json"))
                save(root/"metrics.json",m)
                log(out/"updates.jsonl",m)
                if m["adam_steps"]!=8*u or m["peak"]>.6*1024**3 or m["cpu_cuda_prob"]>5e-5:
                    raise ValueError("PPO technical gate")
                if pilot and min(m["changed"],m["weight_delta"],m["gradient"])<=0:
                    raise ValueError("Pilot actor did not change")
                try:
                    save(out/"latest.json",dict(update=u,finished=u==n,metrics=m))
                except PermissionError as exc:
                    log(out/"progress-warnings.jsonl",dict(update=u,error=str(exc)))
                print(phase,u,m["success"],round(m["active_s"],2),flush=True)
        save(out/"summary.json",dict(arm=arm,last=u,phase=phase,metrics=m))
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


def worker_ready(_):
    import os
    return os.getpid()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("RV02R1",))
    p.add_argument("--workers",type=int,choices=(2,3),default=2)
    args=p.parse_args()
    run(args.phase,args.workers)
