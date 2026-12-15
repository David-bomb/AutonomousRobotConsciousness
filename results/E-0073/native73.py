"""Native E18 episodes, on-policy CUDA updates, and frozen E18-dev evaluations."""
from collections import Counter
from functools import lru_cache
import argparse
import io
import multiprocessing as mp
import time
from data73 import HERE,RUNS,Status,bank,begin,env_for,order,read,record,setup,wave,write
from actor73 import BlindView,MOVES,Policy,fresh,load_head,np,sha,torch

def save_head(head,path):
    stream=io.BytesIO()
    torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},stream)
    path.write_bytes(stream.getvalue())

@lru_cache(maxsize=3)
def weights(path):return load_head(path)

def episode(job):
    row,arm,path,idx,seed=job
    head=weights(path);actor=Policy(head,arm);env=env_for(row)
    rng=np.random.default_rng([seed,idx]) if seed is not None else None
    samples=[];oldp=[];moves=[];reasons=Counter();belief=[];sec=time.perf_counter()
    fallback_steps=fallback_changed=0
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);x,b,t,d=actor.encode(v)
        with torch.no_grad():logits=head(torch.from_numpy(x),torch.from_numpy(b)).double()
        probs=logits.softmax(-1).numpy()
        if not x[0,4]:
            fallback_steps+=1
            fallback_changed+=int(int(logits.argmax())!=int(x[:,0].argmax()))
        a=int(rng.choice(8,p=probs)) if rng is not None else int(logits.argmax())
        moves.append(str(a));reasons[d["reason"]]+=1
        if d["eligible"]:
            belief.append([env.steps,t,d.get("log_mass"),d["zero"],d["resamples"],d["min_ess"],d["final_ess"],d["ancestors"],d["max_weight"],d.get("match",0.)])
        if rng is not None:
            samples.append((x,b))
            oldp.append(float(np.log(probs[a])))
        env.step(MOVES[a])
    rec=dict(serial=idx,name=row["name"],family=row["family"],status=env.status.name,
             success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(moves),
             refuels=env.refuels,repairs=env.repairs,seconds=time.perf_counter()-sec,reasons=dict(reasons),belief=belief,
             fallback_steps=fallback_steps,fallback_changed=fallback_changed)
    if rng is None:return rec,None
    d={p:v for p,v,_ in wave(env.level.grid,[env.level.goal])}
    start,end=d[env.level.start],d[env.position]
    rec.update(start_length=start,end_length=end,reward=rec["success"]+.15*float(np.clip((start-end)/max(1,start),-1,1))-.001*min(env.steps,150))
    return rec,(*[np.stack(z) for z in zip(*samples)],np.asarray(oldp))

def tensor(a):return torch.as_tensor(a,device="cuda")
def learn(head,opt,rr,rng,out,save):
    observations,sets=zip(*rr)
    x,b,old=(np.concatenate(z) for z in zip(*sets))
    a=np.asarray([int(c) for r in observations for c in r["moves"]])
    rew=np.asarray([r["reward"] for r in observations]);adv=np.repeat(rew-rew.mean(),[r["steps"] for r in observations])
    xx,bb=tensor(x),tensor(b);before_params=[p.detach().clone() for p in head.parameters()]
    with torch.no_grad():before=head(xx,bb).softmax(-1)
    n=0;grad=0.;error=0.
    for _ in range(2):
        ix=rng.permutation(len(a))
        for st in range(0,len(ix),64):
            sel=ix[st:st+64];acts=tensor(a[sel]);advantages=tensor(adv[sel]).float()
            lp=head(xx[sel],bb[sel]).log_softmax(-1).gather(1,acts[:,None]).squeeze(1)
            ratio=(lp-tensor(old[sel])).exp()
            if n==0:
                error=float((ratio.detach()-1).abs().max())
                if error>1e-4:raise ValueError(f"Behavior mismatch {error}")
                if save:np.savez_compressed(out/"batch.npz",x=x[sel],base=b[sel],actions=a[sel],old=old[sel],adv=adv[sel])
            loss=-torch.minimum(ratio*advantages,ratio.clamp(.8,1.2)*advantages).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            grad=max(grad,float(torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)))
            opt.step();n+=1
    with torch.no_grad():
        after=head(xx,bb).softmax(-1)
        shift=(after-before).abs().amax(-1)
        j=int(shift.argmax())
        if save:np.savez_compressed(out/"proof.npz",x=x[j],base=b[j],before=before[j].cpu().numpy(),after=after[j].cpu().numpy())
    return dict(steps=len(a),adam=n,gradient=grad,weight_delta=max(float((p.detach()-v).abs().max()) for p,v in zip(head.parameters(),before_params)),
        physical=float(shift.max()),changed=int((shift>1e-8).sum()),initial_ratio_error=error,peak_reserved=torch.cuda.max_memory_reserved(),
        peak_allocated=torch.cuda.max_memory_allocated(),success=sum(r["success"] for r in observations))

def train(tag):
    out=begin(tag);start=time.perf_counter();setup()
    arm=tag[-1];pilot=tag.startswith("CG02p")
    N=16 if pilot else read(RUNS/"budget.json")["N"]
    seed=7312 if pilot else 7313
    maps=order(bank("fit"))[0 if pilot else 16:16 if pilot else 16+N]
    assert len(maps)==N and len({r["name"] for r in maps})==N
    torch.cuda.set_per_process_memory_fraction(768*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    head=fresh().cuda();opt=torch.optim.Adam(head.parameters(),lr=.001);rng=np.random.default_rng(7302)
    src=out/"initial.pt";save_head(head,src)
    all_marks=[]
    with mp.get_context("spawn").Pool(2,initializer=setup) as pool:
        for i in range(0,N,8):
            jobs=[(maps[j],arm,src,j,seed) for j in range(i,i+8)]
            rr=list(pool.imap(episode,jobs))
            for rec,_ in rr:record(out/"episodes.jsonl",rec)
            marks=learn(head,opt,rr,rng,out,i==0)
            src=out/f"update-{(i+8)//8:03}.pt";save_head(head,src)
            marks.update(episodes=i+8,sha=sha(src))
            all_marks.append(marks);record(out/"updates.jsonl",marks)
            if i+8==N//2:(out/"half.pt").write_bytes(src.read_bytes())
            if marks["peak_reserved"]>768*2**20:raise ValueError("GPU cap")
    (out/"final.pt").write_bytes(src.read_bytes())
    summary=dict(arm=arm,N=N,seed=seed,seconds=time.perf_counter()-start,device=torch.cuda.get_device_name(0),
                 success=sum(m["success"] for m in all_marks),steps=sum(m["steps"] for m in all_marks),
                 gradient=max(m["gradient"] for m in all_marks),physical=max(m["physical"] for m in all_marks),
                 peak_reserved=max(m["peak_reserved"] for m in all_marks),adam=sum(m["adam"] for m in all_marks))
    write(out/"result.json",summary);print(summary,flush=True)
    if min(summary["gradient"],summary["physical"])<=0:raise ValueError("No learning signal")

def budget():
    out=RUNS/"budget.json"
    if out.exists():raise FileExistsError(out)
    pilots={a:read(RUNS/f"CG02p-{a}/result.json") for a in "UG"}
    if not all(r["gradient"]>0 and r["physical"]>0 and r["peak_reserved"]<=768*2**20 for r in pilots.values()):raise ValueError("Pilot failed")
    seconds=sum(r["seconds"] for r in pilots.values())
    N=max([n for n in (64,128,256,512) if n/16*seconds<=1500] or [16])
    write(out,dict(N=N,pilots=pilots,predicted_seconds=N/16*seconds));print(read(out))
def dev():
    out=begin("CG03");rr=bank("dev");summary={}
    with mp.get_context("spawn").Pool(2,initializer=setup) as pool:
        for arm in "UG":
            for phase in ("initial","half","final"):
                path=RUNS/f"CG02t-{arm}"/f"{phase}.pt";name=f"{arm}-{phase}";data=[]
                for rec,_ in pool.imap(episode,[(r,arm,path,i,None) for i,r in enumerate(rr)]):
                    record(out/(name+".jsonl"),rec);data.append(rec)
                summary[name]=dict(success=sum(r["success"] for r in data),win_steps=sum(r["steps"] for r in data if r["success"]),
                    steps=sum(r["steps"] for r in data),seconds=sum(r["seconds"] for r in data),sha=sha(path))
                write(out/"progress.json",summary);print(name,summary[name],flush=True)
    best=max(("initial","half","final"),key=lambda k:(summary["G-"+k]["success"],-summary["G-"+k]["win_steps"]))
    source=RUNS/"CG02t-G"/(best+".pt")
    (out/"selected.pt").write_bytes(source.read_bytes())
    write(out/"result.json",dict(candidates=summary,selected=best,sha=sha(source)))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=["CG02p-U","CG02p-G","CG02t-U","CG02t-G","budget","CG03"])
    tag=parser.parse_args().tag
    if tag=="budget":budget()
    elif tag=="CG03":dev()
    else:train(tag)
