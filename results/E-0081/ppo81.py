"""Train only the additional physical head, with one full native return per episode."""
from functools import lru_cache
import argparse
import multiprocessing as mp
import time
from data81 import *
from actor81 import BlindView,Encoder,MOVES,fresh,probabilities,save_bundle,unpack
from scale81 import logits

@lru_cache(maxsize=2)
def loaded(path):return unpack(path)

def rollout(job):
    row,src,serial,seed=job;head,c=loaded(src);enc=Encoder();rng=np.random.default_rng([seed,serial])
    e=environment(row);moves=[];xs=[];bs=[];old=[];switches=opportunities=0
    while e.status is Status.RUNNING:
        v=BlindView.observe(e.view);x,d,g,ids=enc.encode(v);b=logits(d,g,ids,c)
        with torch.no_grad():
            z=head(torch.from_numpy(x),torch.from_numpy(b))
            p=probabilities(z,torch.isfinite(z)).double().numpy()
        p/=p.sum();a=int(rng.choice(8,p=p))
        xs.append(x);bs.append(b);old.append(np.log(p[a]));moves.append(a);switches+=int(a!=g);opportunities+=len(ids)>1
        e.step(MOVES[a])
    r=dict(serial=serial,name=row["name"],family=row["family"],switches=switches,opportunities=int(opportunities),**outcome(e,moves))
    return r,(np.stack(xs),np.stack(bs),np.asarray(old))

def gpu(x):return torch.as_tensor(x,device="cuda")
def learn(head,opt,rr,rng,out,save):
    ep,values=zip(*rr);x,b,old=[np.concatenate(v) for v in zip(*values)]
    actions=np.array([int(a) for r in ep for a in r["moves"]])
    reward=np.array([r["reward"] for r in ep]);advs=np.repeat(reward-reward.mean(),[r["steps"] for r in ep])
    # Fixed-size minibatches for optimization; separate panels keep full-episode memory off the GPU.
    panel_ix=np.flatnonzero(np.isfinite(b).sum(1)>1)[:128]
    if not len(panel_ix):panel_ix=np.arange(min(128,len(b)))
    xx,bb=gpu(x[panel_ix]),gpu(b[panel_ix]);mask=torch.isfinite(bb)
    before_params=[p.detach().clone() for p in head.parameters()]
    with torch.no_grad():before=probabilities(head(xx,bb),mask)
    grad=0.;n_adam=0;err=0.
    for _ in range(2):
        order=rng.permutation(len(actions))
        for st in range(0,len(order),64):
            ix=order[st:st+64];a=gpu(actions[ix]);base=gpu(b[ix])
            p=probabilities(head(gpu(x[ix]),base),torch.isfinite(base))
            lp=p.gather(1,a[:,None]).squeeze(1).log()
            ratio=(lp-gpu(old[ix])).exp();adv=gpu(advs[ix]).float()
            if n_adam==0:
                err=float((ratio.detach()-1).abs().max())
                if err>1e-4 or not torch.isfinite(ratio).all():raise ValueError("Behavior-policy mismatch")
                if save:np.savez_compressed(out/"batch.npz",x=x[ix],base=b[ix],a=actions[ix],old_logp=old[ix],adv=advs[ix])
            loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            grad=max(grad,float(torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)))
            opt.step();n_adam+=1
    with torch.no_grad():
        after=probabilities(head(xx,bb),mask);shift=(after-before).abs().amax(-1)
        if save:np.savez_compressed(out/"proof.npz",x=x[panel_ix],base=b[panel_ix],before=before.cpu().numpy(),after=after.cpu().numpy())
    return dict(steps=len(actions),success=sum(r["success"] for r in ep),reward=reward.tolist(),gradient=grad,
        weight_delta=max(float((p.detach()-v).abs().max()) for p,v in zip(head.parameters(),before_params)),
        physical=float(shift.max()),changed=int((shift>1e-8).sum()),ratio_error=err,adam=n_adam,
        peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated())

def train(tag):
    out=begin(tag);start=time.perf_counter();setup()
    win=read(RUN/"M02/result.json");c=win["c"];pilot=tag=="M03p"
    N=16 if pilot else read(RUN/"budget.json")["N"];seed=8114 if pilot else 8115
    rr=bank("pilot" if pilot else "train")[:N]
    assert len(rr)==len({r["name"] for r in rr})==N
    torch.cuda.set_per_process_memory_fraction(512*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    head=fresh().cuda();opt=torch.optim.Adam(head.parameters(),lr=.001);rng=np.random.default_rng(8104)
    src=out/"initial.pt";save_bundle(src,head,c)
    updates=[]
    with mp.get_context("spawn").Pool(2,initializer=setup) as pool:
        for i in range(0,N,8):
            batch=list(pool.imap(rollout,[(rr[j],src,j,seed) for j in range(i,i+8)]))
            for rec,_ in batch: record(out/"episodes.jsonl",rec)
            diag=learn(head,opt,batch,rng,out,save=i==0)
            src=out/f"u-{(i+8)//8:03}.pt";save_bundle(src,head,c)
            diag.update(episodes=i+8,sha=sha(src));updates.append(diag);record(out/"updates.jsonl",diag)
            if diag["peak_reserved"]>512*2**20:raise ValueError("CUDA limit")
    (out/"final.pt").write_bytes(src.read_bytes())
    summary=dict(N=N,c=c,winner=win["winner"],device=torch.cuda.get_device_name(0),seconds=time.perf_counter()-start,
        seed=seed,success=sum(v["success"] for v in updates),steps=sum(v["steps"] for v in updates),
        gradient=max(v["gradient"] for v in updates),weight_delta=max(v["weight_delta"] for v in updates),
        physical=max(v["physical"] for v in updates),peak_reserved=max(v["peak_reserved"] for v in updates),adam=sum(v["adam"] for v in updates))
    write(out/"result.json",summary);print(tag,summary,flush=True)
    if min(summary["gradient"],summary["weight_delta"],summary["physical"])<=0:raise ValueError("No physical update")
def budget():
    out=RUN/"budget.json"
    if out.exists():raise FileExistsError(out)
    s=read(RUN/"M03p/result.json");assert min(s["gradient"],s["weight_delta"],s["physical"])>0 and s["peak_reserved"]<=512*2**20
    n=max([k for k in (64,128,256) if k*s["seconds"]/16<=750] or [16])
    write(out,dict(N=n,estimated_seconds=n*s["seconds"]/16,pilot=s));print("N",n)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("M03p","M03t","budget"));tag=p.parse_args().tag
    if tag=="budget":budget()
    else:train(tag)
