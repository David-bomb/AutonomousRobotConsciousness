"""Completed native rollout batches followed by physical CUDA PPO; explicit bank allowlist."""
import argparse
from collections import Counter
import multiprocessing as mp
import time
from data75 import RUNS,Status,bank,begin,env_for,read,record,setup,train_order,wave,write
from actor75 import BlindView,MOVES,Policy,fresh,np,sha,torch
from native73 import learn,save_head,weights

def episode(job):
    row,arm,src,serial,seed=job
    head=weights(src);actor=Policy(head,arm);env=env_for(row)
    rng=np.random.default_rng([seed,serial]) if seed is not None else None
    samples=[];oldp=[];moves=[];reasons=Counter();search=Counter();belief=[];nf=diff=0
    start=time.perf_counter()
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);x,b,t,d=actor.encode(v)
        with torch.no_grad():logits=head(torch.from_numpy(x),torch.from_numpy(b)).double()
        probs=logits.softmax(-1).numpy();greedy=int(logits.argmax())
        a=int(rng.choice(8,p=probs)) if rng is not None else greedy
        reasons[d["reason"]]+=1;search[d.get("search","none")]+=1
        if d["eligible"]:
            belief.append([env.steps,t,d["positive"],d["ess"],d["evidence"],d["draws"],d.get("paths"),d.get("expanded",0)])
        if not x[0,4]:
            nf+=1;diff+=int(greedy!=int(x[:,0].argmax()))
        if rng is not None:
            samples.append((x,b));oldp.append(float(np.log(probs[a])))
        moves.append(str(a));env.step(MOVES[a])
    rec=dict(serial=serial,name=row["name"],family=row["family"],status=env.status.name,
            success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(moves),
            refuels=env.refuels,repairs=env.repairs,seconds=time.perf_counter()-start,reasons=dict(reasons),
            search=dict(search),belief=belief,fallback_steps=nf,fallback_changed=diff)
    if rng is None:return rec,None
    d={p:v for p,v,_ in wave(env.level.grid,[env.level.goal])};ds,de=d[env.level.start],d[env.position]
    rec.update(start_length=ds,end_length=de,reward=rec["success"]+.15*float(np.clip((ds-de)/max(1,ds),-1,1))-.001*min(env.steps,150))
    return rec,(*[np.stack(z) for z in zip(*samples)],np.asarray(oldp))

def train(tag):
    out=begin(tag);start=time.perf_counter();setup()
    arm=tag[-1];pilot=tag.startswith("DP02p")
    N=16 if pilot else read(RUNS/"budget.json")["N"];seed=7512 if pilot else 7513
    shift=0 if pilot else 16
    rr=train_order(bank("fit"))[shift:shift+N];assert len(rr)==len({r["name"] for r in rr})==N
    torch.cuda.set_per_process_memory_fraction(768*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    head=fresh().cuda();opt=torch.optim.Adam(head.parameters(),lr=.001);rng=np.random.default_rng(7502)
    src=out/"initial.pt";save_head(head,src);updates=[]
    with mp.get_context("spawn").Pool(2,initializer=setup) as pool:
        for i in range(0,N,8):
            batch=list(pool.imap(episode,[(rr[j],arm,src,j,seed) for j in range(i,i+8)]))
            for rec,_ in batch:record(out/"episodes.jsonl",rec)
            diag=learn(head,opt,batch,rng,out,save=i==0)
            src=out/f"update-{(i+8)//8:03}.pt";save_head(head,src)
            diag.update(episodes=i+8,sha=sha(src));updates.append(diag);record(out/"updates.jsonl",diag)
            if i+8==N//2:(out/"half.pt").write_bytes(src.read_bytes())
            if diag["peak_reserved"]>768*2**20:raise ValueError("Exceeded memory budget")
    (out/"final.pt").write_bytes(src.read_bytes())
    summary=dict(arm=arm,N=N,seed=seed,seconds=time.perf_counter()-start,device=torch.cuda.get_device_name(0),
                 success=sum(m["success"] for m in updates),steps=sum(m["steps"] for m in updates),
                 gradient=max(m["gradient"] for m in updates),physical=max(m["physical"] for m in updates),
                 peak_reserved=max(m["peak_reserved"] for m in updates),adam=sum(m["adam"] for m in updates))
    write(out/"result.json",summary);print(summary,flush=True)
    if min(summary["gradient"],summary["physical"])<=0:raise ValueError("No learning signal")

def budget():
    out=RUNS/"budget.json"
    if out.exists():raise FileExistsError(out)
    pilots={a:read(RUNS/f"DP02p-{a}/result.json") for a in "RP"}
    assert all(r["gradient"]>0 and r["physical"]>0 and r["peak_reserved"]<=768*2**20 for r in pilots.values())
    s=sum(r["seconds"] for r in pilots.values())
    n=max([k for k in (64,128,256,512) if k*s/16<=1100] or [16])
    write(out,dict(N=n,pilots=pilots,predicted_seconds=n*s/16));print(read(out))
def dev():
    out=begin("DP03");rr=bank("dev");summary={}
    with mp.get_context("spawn").Pool(2,initializer=setup) as pool:
        for arm in "RP":
            for phase in ("initial","half","final"):
                path=RUNS/f"DP02t-{arm}"/f"{phase}.pt";key=f"{arm}-{phase}";data=[]
                for rec,_ in pool.imap(episode,[(r,arm,path,i,None) for i,r in enumerate(rr)]):
                    record(out/(key+".jsonl"),rec);data.append(rec)
                summary[key]=dict(success=sum(r["success"] for r in data),win_steps=sum(r["steps"] for r in data if r["success"]),
                    steps=sum(r["steps"] for r in data),seconds=sum(r["seconds"] for r in data),sha=sha(path))
                write(out/"progress.json",summary);print(key,summary[key],flush=True)
    best=max(("initial","half","final"),key=lambda k:(summary["P-"+k]["success"],-summary["P-"+k]["win_steps"]))
    source=RUNS/"DP02t-P"/(best+".pt")
    (out/"selected.pt").write_bytes(source.read_bytes())
    write(out/"result.json",dict(candidates=summary,selected=best,sha=sha(source)))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("DP02p-R","DP02p-P","budget","DP02t-R","DP02t-P","DP03"));tag=p.parse_args().tag
    if tag=="budget":budget()
    elif tag=="DP03":dev()
    else:train(tag)
