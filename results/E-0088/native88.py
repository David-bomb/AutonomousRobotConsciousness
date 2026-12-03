"""Paired physical episodes, bounded CUDA PPO, and held-out development comparisons."""
from collections import Counter
import argparse
import multiprocessing as mp
import time
from data88 import RUNS,Status,bank,begin,env_for,read,record,setup,splits,wave,write
from actor88 import BlindView,MOVES,Policy,fresh,np,sha,torch
from native73 import learn,save_head,weights
CAP=int(.32*2**30)
def episode(job):
    row,arm,src,serial,seed=job;head=weights(src);actor=Policy(head,arm);env=env_for(row)
    rng=np.random.default_rng([seed,serial]) if seed is not None else None
    samples=[];oldp=[];moves=[];reasons=Counter();counts=Counter();belief=[];start=time.perf_counter()
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);x,b,t,d=actor.encode(v)
        with torch.no_grad():logits=head(torch.from_numpy(x),torch.from_numpy(b)).double()
        probs=logits.softmax(-1).numpy();greedy=int(logits.argmax())
        a=int(rng.choice(8,p=probs)) if rng is not None else greedy
        reasons[d["reason"]]+=1
        for key in ("drawn","connected","sensor","n"):counts[key]+=d.get(key,0)
        counts["support_multiple"]+=int(d["support"]>1);counts["greedy_changed"]+=int(greedy!=d["g"])
        if not d["n"]:
            counts["fallback_steps"]+=1;counts["fallback_changed"]+=int(a!=d["g"])
        else:belief.append([env.steps,t,d["n"],d["drawn"],d["connected"],d["sensor"],d["distinct"],d["mass"],d["support"]])
        if rng is not None:
            samples.append((x,b));oldp.append(float(np.log(probs[a])))
        moves.append(str(a));env.step(MOVES[a])
    rec=dict(serial=serial,name=row["name"],family=row["family"],status=env.status.name,
            success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(moves),
            refuels=env.refuels,repairs=env.repairs,seconds=time.perf_counter()-start,
            reasons=dict(reasons),counts=dict(counts),belief=belief)
    if counts["fallback_changed"]:raise AssertionError("hard fallback")
    if rng is None:return rec,None
    d={p:v for p,v,_ in wave(env.level.grid,[env.level.goal])};ds,de=d[env.level.start],d[env.position]
    rec.update(start_length=ds,end_length=de,reward=rec["success"]+.15*float(np.clip((ds-de)/max(1,ds),-1,1))-.001*min(env.steps,150))
    return rec,(*[np.stack(z) for z in zip(*samples)],np.asarray(oldp))

def train(tag):
    out=begin(tag);start=time.perf_counter();setup();arm=tag[-1];pilot=tag.startswith("RG02p")
    N=16 if pilot else read(RUNS/"budget.json")["N"];seed=8812 if pilot else 8813
    shift=0 if pilot else 16;rr=splits()["rl"][shift:shift+N];assert len(rr)==N
    torch.cuda.set_per_process_memory_fraction(CAP/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    head=fresh().cuda();opt=torch.optim.Adam(head.parameters(),lr=.001);rng=np.random.default_rng(8802)
    src=out/"initial.pt";save_head(head,src);updates=[]
    with mp.get_context("spawn").Pool(2,initializer=setup) as pool:
        for i in range(0,N,8):
            batch=list(pool.imap(episode,[(rr[j],arm,src,j,seed) for j in range(i,i+8)]))
            for rec,_ in batch:record(out/"episodes.jsonl",rec)
            diag=learn(head,opt,batch,rng,out,save=i==0)
            src=out/f"update-{(i+8)//8:03}.pt";save_head(head,src)
            diag.update(episodes=i+8,sha=sha(src));updates.append(diag);record(out/"updates.jsonl",diag)
            if diag["peak_reserved"]>CAP:raise ValueError("Exceeded memory budget")
    (out/"final.pt").write_bytes(src.read_bytes())
    summary=dict(arm=arm,N=N,seed=seed,seconds=time.perf_counter()-start,device=torch.cuda.get_device_name(0),
                 success=sum(m["success"] for m in updates),steps=sum(m["steps"] for m in updates),
                 adam=sum(m["adam"] for m in updates),**{k:max(m[k] for m in updates)
                 for k in ("gradient","physical","weight_delta","peak_reserved","peak_allocated")})
    write(out/"result.json",summary);print(summary,flush=True)
    if min(summary["gradient"],summary["weight_delta"],summary["physical"])<=0:raise ValueError("No learning signal")

def budget():
    out=RUNS/"budget.json"
    if out.exists():raise FileExistsError(out)
    pilots={a:read(RUNS/f"RG02p-{a}/result.json") for a in "IJ"}
    assert all(min(r["gradient"],r["physical"],r["weight_delta"])>0 and r["peak_reserved"]<=CAP for r in pilots.values())
    s=sum(r["seconds"] for r in pilots.values());n=max([k for k in (64,128,256) if k*s/16<=1000] or [16])
    write(out,dict(N=n,pilots=pilots,predicted_seconds=n*s/16));print(read(out))
def compare(tag):
    out=begin(tag);rr=bank("dev") if tag=="RG03D" else splits()["H"];summary={}
    with mp.get_context("spawn").Pool(2,initializer=setup) as pool:
        for key,arm,phase in [("G05","G05","initial")]+[(f"{a}-{p}",a,p) for a in "IJ" for p in ("initial","final")]:
            src=RUNS/f"RG02t-{arm if arm!='G05' else 'J'}"/(phase+".pt");data=[]
            for rec,_ in pool.imap(episode,[(r,arm,src,i,None) for i,r in enumerate(rr)]):
                record(out/(key+".jsonl"),rec);data.append(rec)
            summary[key]=dict(success=sum(r["success"] for r in data),win_steps=sum(r["steps"] for r in data if r["success"]),
               steps=sum(r["steps"] for r in data),seconds=sum(r["seconds"] for r in data),sha=sha(src),
               statuses=dict(Counter(r["status"] for r in data)),
               families={f:sum(r["success"] for r in data if r["family"]==f) for f in sorted({r["family"] for r in data})})
            write(out/"progress.json",summary);print(tag,key,summary[key]["success"],flush=True)
    result=dict(candidates=summary)
    if tag=="RG03D":
        best=max(("initial","final"),key=lambda k:(summary["J-"+k]["success"],-summary["J-"+k]["win_steps"]))
        src=RUNS/"RG02t-J"/(best+".pt");(out/"selected.pt").write_bytes(src.read_bytes())
        result.update(selected=best,sha=sha(src))
    write(out/"result.json",result)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("RG02p-I","RG02p-J","budget","RG02t-I","RG02t-J","RG03H","RG03D"));tag=p.parse_args().tag
    if tag=="budget":budget()
    elif tag.startswith("RG03"):compare(tag)
    else:train(tag)

