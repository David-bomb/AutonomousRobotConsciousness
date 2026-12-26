"""Native PPO updates through all route and per-action weights after frame alignment."""
import multiprocessing as mp
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import time
from functools import lru_cache
from actor66 import BlindView, MOVES, Policy, np, read_model, save_model, sha, tensors, torch
from common66 import HERE,RUNS,Status,bank,begin,env_for,lines,read,record,setup,write
from maze.grid import wave


@lru_cache(maxsize=1)
def model(path):return read_model(path)


def rollout(job):
    row,path,width,i,seed=job
    net,_=model(path);policy=Policy(net,width)
    env=env_for(row);rng=np.random.default_rng([seed,i])
    items=[];oldp=[];moves=[];feature_seconds=0.
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);start=time.perf_counter()
        data=policy.orbit.bundle(v,policy.frames)
        feature_seconds+=time.perf_counter()-start
        z=policy.eval_view(v)
        p=np.exp(z-z.max());p/=p.sum()
        a=int(rng.choice(8,p=p))
        moves.append(str(a));oldp.append(float(np.log(p[a])));items.append(data);env.step(MOVES[a])
    d={p:v for p,v,_ in wave(env.level.grid,[env.level.goal])}
    start,end=d[env.level.start],d[env.position]
    success=int(env.status is Status.SUCCESS)
    r=dict(serial=i,name=row["name"],family=row["family"],status=env.status.name,
           success=success,steps=env.steps,moves="".join(moves),refuels=env.refuels,repairs=env.repairs,
           start_length=start,end_length=end,reward=success+.15*float(np.clip((start-end)/max(1,start),-1,1))-.001*min(env.steps,150),
           feature_seconds=feature_seconds,frame_evaluations=policy.orbit.calls)
    return r,tuple(np.stack(vals) for vals in zip(*items)),np.asarray(oldp,np.float64)


def update(net,opt,records,rng,proof):
    rows,items,oldps=zip(*records)
    data=[np.concatenate(group) for group in zip(*items)]
    rewards=np.array([r["reward"] for r in rows])
    adv=(rewards-rewards.mean())*16/15
    advantages=np.repeat(adv,[r["steps"] for r in rows])
    actions=np.fromiter((int(a) for r in rows for a in r["moves"]),dtype=np.int64)
    old=np.concatenate(oldps)
    assert len(actions)==len(old)==len(data[0])==len(advantages)
    panel=tensors([x[:64] for x in data],"cuda")
    with torch.no_grad():before=net(*panel).softmax(-1)
    weights={k:v.detach().clone() for k,v in net.named_parameters()}
    grad={};n_adam=0
    for epoch in range(2):
        order=rng.permutation(len(actions))
        for lo in range(0,len(order),64):
            ix=order[lo:lo+64]
            xx=tensors([x[ix] for x in data],"cuda");logits=net(*xx)
            a,prev,value=tensors([x[ix] for x in (actions,old,advantages)],"cuda")
            lp=logits.log_softmax(-1).gather(1,a[:,None]).squeeze(1)
            ratio=(lp-prev).exp()
            loss=-torch.minimum(ratio*value,ratio.clamp(.8,1.2)*value).mean()
            first=lo==0 and epoch==0
            if first:
                error=float((ratio.detach()-1).abs().max())
                if not torch.isfinite(ratio).all() or error>1.e-4:raise ValueError(f"PPO old likelihood mismatch {error}")
                if proof:
                    np.savez_compressed(proof/"batch.npz",**{f"x{k}":x[ix] for k,x in enumerate(data)},
                             indices=ix,actions=actions[ix],old_logp=old[ix],adv=advantages[ix],new_logp=lp.detach().cpu().numpy())
            opt.zero_grad();loss.backward()
            if first:
                grad={g:max(float(v.grad.norm()) for k,v in net.named_parameters() if k.startswith(g))
                      for g in ("route","turn")}
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step();n_adam+=1
    with torch.no_grad():
        after=net(*panel).softmax(-1);shift=float((after-before).abs().max())
        delta={g:max(float((v-weights[k]).abs().max()) for k,v in net.named_parameters() if k.startswith(g)) for g in ("route","turn")}
        if proof:
            np.savez_compressed(proof/"panel.npz",**{f"x{k}":x[:64] for k,x in enumerate(data)},
                                before=before.cpu().numpy(),after=after.cpu().numpy())
    return dict(steps=len(actions),success=sum(r["success"] for r in rows),advantage=adv.tolist(),
          gradient=grad,delta=delta,physical=shift,max_initial_ratio_error=error,adam_steps=n_adam,
          allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


def main(phase):
    assert phase in ("S03p-F","S03p-G","S03t-F","S03t-G","budget")
    out=begin(phase,["ppo66.py","evaluate66.py"])
    if phase=="budget":
        pilots=[read(RUNS/f"S03p-{arm}"/"result.json") for arm in "FG"]
        plans=[read(RUNS/f"S03p-{arm}"/"plan.json") for arm in "FG"]
        assert plans[0]==plans[1] and len(plans[0])==16
        secs=[p["seconds"] for p in pilots]
        n=max([64]+[n for n in (64,128,256,512,1024,2048) if n*sum(secs)/16<=1200])
        b=dict(N=n,pilot_seconds=secs,prediction_seconds=n*sum(secs)/16)
        write(out/"result.json",b);write(HERE/"budget.json",b);return
    setup()
    assert read(RUNS/"S01/summary.json")["I-g0"]["score"]==59
    torch.cuda.set_per_process_memory_fraction(min(1.,800*1024**2/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()
    arm=phase[-1];width=1 if arm=="F" else 8
    pilot=phase.startswith("S03p");shift=1000 if pilot else 0
    n=16 if pilot else read(HERE/"budget.json")["N"]
    rows=bank("fit");groups=[[r for r in rows if r["family"]==f] for f in sorted({r["family"] for r in rows})]
    assert len(groups)==10 and all(len(g)==720 for g in groups)
    rng=np.random.default_rng(66002+shift)
    plan=[groups[i%10][int(rng.integers(720))] for i in range(n)];write(out/"plan.json",[r["name"] for r in plan])
    source=RUNS/"S00/initial-D4.pt"
    net,_=read_model(source);net.cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.0006)
    torch.manual_seed(66004+shift);rng=np.random.default_rng(66004+shift)
    start=time.monotonic()
    with mp.get_context("spawn").Pool(3,initializer=setup) as pool:
        for i in range(0,n,16):
            jobs=[(plan[j],source,width,j,66003+shift) for j in range(i,i+16)]
            eps=[]
            for item in pool.imap_unordered(rollout,jobs):
                record(out/"episodes.jsonl",item[0]);eps.append(item)
            eps.sort(key=lambda j:j[0]["serial"])
            s=update(net,opt,eps,rng,out if pilot else None);done=i+16
            source=out/f"u-{done:05d}.pt";save_model(net,width,source)
            s.update(completed=done,weight=sha(source),elapsed=time.monotonic()-start)
            record(out/"updates.jsonl",s)
            if pilot and min(s["physical"],*s["gradient"].values(),*s["delta"].values())<=0:
                raise ValueError(f"zero physical update: {s}")
            print(phase,done,n,round(s["elapsed"],2),flush=True)
    total=time.monotonic()-start
    write(out/"result.json",dict(N=n,seconds=total,initial=sha(RUNS/"S00/initial-D4.pt"),final=sha(source),
             width=width,gpu=torch.cuda.get_device_name(),plan=sha(out/"plan.json")))


if __name__=="__main__":
    import sys
    main(sys.argv[1])
