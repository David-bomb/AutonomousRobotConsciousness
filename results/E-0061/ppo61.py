"""Native E61 PPO over public physical action log-probabilities of completed episodes."""
from collections import Counter
import multiprocessing as mp
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import time
from actor61 import Actor,pack,np,torch
from common61 import HERE,RUNS,allowed_bank,begin,read,lines,record,save_weights,setup,sha,write
from roll61 import episode


def update(net,opt,episodes,rng,proof):
    rows=[j[0] for j in episodes]
    rewards=np.array([r["reward"] for r in rows])
    advantage=(rewards-rewards.mean())*16/15
    adv=np.repeat(advantage,[r["steps"] for r in rows]).astype(np.float32)
    old=np.concatenate([j[2] for j in episodes])
    items=[x for _,states,_ in episodes for x in states]
    acts=np.fromiter((int(a) for r in rows for a in r["moves"]),dtype=np.int64)
    assert len(items)==len(acts)==len(adv)==len(old)
    panel=pack(items[:64],"cuda")
    with torch.no_grad():before=net(*panel)[0].exp()
    weights={k:v.detach().clone() for k,v in net.named_parameters()}
    grad={};ratio_error=None
    for epoch in range(2):
        order=rng.permutation(len(items))
        for lo in range(0,len(order),64):
            ix=order[lo:lo+64]
            public=pack([items[i] for i in ix],"cuda")
            lp,_=net(*public)
            a,prior,advantages=[torch.as_tensor(z[ix],device="cuda") for z in (acts,old,adv)]
            taken=lp.gather(1,a[:,None]).squeeze(1)
            ratio=(taken-prior).exp()
            loss=-torch.minimum(ratio*advantages,ratio.clamp(.8,1.2)*advantages).mean()
            first=lo==0 and epoch==0
            if first:
                ratio_error=float((ratio.detach()-1).abs().max())
                if not torch.isfinite(ratio).all() or ratio_error>1.e-4:raise ValueError(f"old likelihood mismatch {ratio_error}")
                if proof:
                    np.savez_compressed(proof/"first-batch.npz",**{f"x{k}":z.cpu().numpy() for k,z in enumerate(public)},
                           indices=ix,actions=acts[ix],old_logp=old[ix],adv=adv[ix],new_logp=taken.detach().cpu().numpy())
            opt.zero_grad();loss.backward()
            if first:
                grad={g:max(float(v.grad.norm()) for k,v in net.named_parameters() if k.startswith(g))
                      for g in ("reach","priority")}
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
    with torch.no_grad():
        after=net(*panel)[0].exp()
        physical=float((after-before).abs().max())
        delta={g:max(float((v-weights[k]).abs().max()) for k,v in net.named_parameters() if k.startswith(g))
                      for g in ("reach","priority")}
        if proof:
            np.savez_compressed(proof/"panel.npz",**{f"x{k}":z.cpu().numpy() for k,z in enumerate(panel)},
                    before=before.cpu().numpy(),after=after.cpu().numpy())
    return dict(steps=len(items),success=sum(r["success"] for r in rows),advantage=advantage.tolist(),gradient=grad,
           delta=delta,physical=physical,max_initial_ratio_error=ratio_error,peak_allocated=torch.cuda.max_memory_allocated(),
           peak_reserved=torch.cuda.max_memory_reserved())


def main(phase):
    assert phase in ("H04p","H04t")
    out=begin(phase,{HERE/f for f in ("ppo61.py","common61.py","roll61.py")})
    setup();torch.cuda.set_per_process_memory_fraction(min(1.,750*1024**2/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()
    initial=RUNS/"H02t/A-2400.pt"
    assert sha(initial)==read(RUNS/"H03/A-score.json")["weight"]
    pilot=phase=="H04p";shift=1000 if pilot else 0
    n=32 if pilot else read(HERE/"budget.json")["N"]
    rows=allowed_bank("rl");families=sorted({r["family"] for r in rows})
    groups=[[r for r in rows if r["family"]==f] for f in families]
    assert len(groups)==10 and all(len(g)==720 for g in groups)
    maps=np.random.default_rng(61005+shift)
    plan=[groups[i%10][int(maps.integers(720))] for i in range(n)]
    write(out/"plan.json",[r["name"] for r in plan])
    source=initial
    torch.manual_seed(61007+shift);rng=np.random.default_rng(61007+shift)
    net=Actor().cuda();net.load_state_dict(torch.load(source,map_location="cuda",weights_only=True))
    opt=torch.optim.Adam(net.parameters(),lr=.00015)
    start=time.monotonic()
    with mp.get_context("spawn").Pool(3,initializer=setup) as pool:
        for i in range(0,n,16):
            jobs=[(plan[j],source,j,61006+shift) for j in range(i,i+16)]
            eps=[]
            for item in pool.imap_unordered(episode,jobs):
                record(out/"episodes.jsonl",item[0]);eps.append(item)
            eps.sort(key=lambda j:j[0]["serial"])
            done=i+16
            proof=out/f"panel-{done:03d}" if pilot else None
            if proof:proof.mkdir()
            s=update(net,opt,eps,rng,proof)
            source=out/f"u-{done:05d}.pt";save_weights(net,source)
            s.update(completed=done,elapsed=time.monotonic()-start,weight=sha(source))
            record(out/"updates.jsonl",s)
            if pilot and min(s["physical"],*s["gradient"].values(),*s["delta"].values())<=0:
                raise ValueError(f"no physical update in pilot {done}")
            if pilot or done%128==0:print(phase,done,n,s["elapsed"],flush=True)
    total=time.monotonic()-start
    write(out/"result.json",dict(N=n,seconds=total,initial=sha(initial),final=sha(source),gpu=torch.cuda.get_device_name()))
    if pilot:
        target=max([256]+[n for n in (256,512,1024,2048,4096) if n*total/32<=1500])
        write(HERE/"budget.json",dict(N=target,pilot_seconds=total,predicted_seconds=target*total/32))


if __name__=="__main__":
    import sys
    main(sys.argv[1])
