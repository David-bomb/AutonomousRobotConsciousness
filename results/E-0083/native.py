import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import multiprocessing
import os
import traceback

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
from policy_impl import HERE, MOVES, BlindView, Head, Policy, base, load_head, np, torch

from maze.environment import Environment, Status
from maze.grid import wave
from maze.levels import Level

RUNS=HERE/"runs"
BANKS={"train":(HERE.parent/"E-0020/train-t01/train.jsonl","ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"),
       "dev":(HERE.parent/"E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
ARCHIVE=(HERE.parent/"E-0070/runs/DP01D/episodes.jsonl","3fe1116bede5e9917d8a5484086563dae0638ee9d6c9e618e3af584ccf974f76")
sha=base.sha

def read(path):return json.loads(path.read_bytes())
def lines(path):return [json.loads(v) for v in path.read_bytes().splitlines()]
def save(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def log(path,data):
    with path.open("a",encoding="utf-8") as f:f.write(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")

def bank(split):
    path,digest=BANKS[split]
    if sha(path)!=digest:raise ValueError("Bank hash changed")
    rows=lines(path)
    assert len({r["name"] for r in rows})==(100 if split=="dev" else 8000)
    return rows

def environment(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))

def split_bins(rows):
    rng=np.random.default_rng(8303)
    return {f:rng.permutation(sorted(r["name"] for r in rows if r["family"]==f)).tolist()
            for f in sorted({r["family"] for r in rows})}

def held_names(bins):
    return [str(n) for f,b in bins.items() for n in b[:32 if f in ("chambers","islands") else 4]]

def schedule(rows):
    bins=split_bins(rows);other=sorted(set(bins)-{"chambers","islands"})
    plan=[]
    for u in range(24):
        names=[n for f in ("chambers","islands") for n in bins[f][32+6*u:32+6*(u+1)]]
        for j in range(4):
            i=u*4+j;names.append(bins[other[i%8]][4+i//8])
        plan.append([(str(n),int(np.random.SeedSequence([8304,u+1,i]).generate_state(1)[0])) for i,n in enumerate(names)])
    assert len({n for block in plan for n,_ in block})==384
    return plan

def setup(split):
    global ROWS,BASELINE
    torch.set_num_threads(1)
    ROWS={r["name"]:r for r in bank(split)}
    BASELINE=base.initial()

@lru_cache(maxsize=3)
def head(path):return load_head(path)

def episode(row,path,mode,seed,reward):
    actor=Policy(head(path),mode,BASELINE)
    env=environment(row)
    rng=np.random.default_rng(seed)
    trace=[]; stats=Counter(); panel={}
    @lru_cache(maxsize=128)
    def scores(view):
        x,p,m,diag=actor.encode(view)
        with torch.no_grad():
            raw=actor.head(*map(torch.from_numpy,(x,p,m)))
            prob=(raw.double()/.8).softmax(-1).numpy()
        return x,p,m,diag,raw.numpy(),prob
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view)
        x,p,m,diag,logits,prob=scores(v)
        vote,coverage,world,gate_ok,target,fallback,allvotes=diag
        active=coverage>0 and m.sum()>1
        a=int(rng.choice(8,p=prob)) if seed is not None and active else int(logits.argmax())
        if seed is not None and active:
            if v not in panel:panel[v]=(x,p,m,prob,np.zeros(8,np.int32))
            panel[v][-1][a]+=1
        baseline=int(np.where(m,p,-1.e4).argmax())
        stats["exception"]+=int(fallback)
        stats["gate"]+=int(gate_ok)
        stats["geometric"]+=int(world["blocks"]>0)
        stats["supported"]+=int(coverage>0)
        stats["zero"]+=int(coverage==0)
        stats["postgate_zero"]+=int(gate_ok and coverage==0)
        stats["different_base"]+=int(a!=baseline)
        stats["different_g05"]+=int(a!=p.argmax())
        stats["blocked"]+=int(coverage>0 and not vote[m].any())
        for key in ("blocks","orders","ess","break_J","break_M","no_path_J","no_path_M","joint_sensor_J","joint_sensor_M","marginal_errors","conflict","rasters_J","rasters_M","raster_ess_J","raster_ess_M","max_mass_J","max_mass_M","room_zero","witness_zero","order_zero","too_many_regions"):
            stats[key]+=world[key]
        trace.append(str(a))
        env.step(MOVES[a])
        stats["hit"]+=int(not env.moved)
    r=dict(name=row["name"],family=row["family"],status=env.status.name,success=int(env.status is Status.SUCCESS),
           steps=env.steps,moves="".join(trace),refuels=env.refuels,repairs=env.repairs,diagnostics=stats,
           early=int(env.steps<=30 and env.status in (Status.EMPTY,Status.BROKEN)))
    if reward:
        dist={pt:d for pt,d,_ in wave(env.level.grid,[env.level.goal])}
        start,end=dist[env.level.start],dist[env.position]
        r.update(d_start=start,d_end=end,reward=r["success"]+.12*float(np.clip((start-end)/max(1,start),-1,1))-.0005*min(env.steps,200))
    data=tuple(np.stack(vals) for vals in zip(*panel.values())) if panel else ()
    return r,data

def worker(job):
    name,path,mode,seed=job
    row=ROWS[name]
    if seed is None:return episode(row,path,mode,None,False)
    control,_=episode(row,RUNS/"RB02P/initial.pt","U",None,True)
    sample,data=episode(row,path,mode,seed,True)
    return dict(control=control,sampled=sample,advantage=sample["reward"]-control["reward"],seed=seed),data

def evaluate(phase,out,pool):
    source=RUNS/("RB02P/initial.pt" if phase.startswith("RB04") else "RB02T/model.pt")
    mode=phase[-1]
    save(out/"inputs.json",dict(source=str(source),weights=sha(source),mode=mode,bank=BANKS["dev"][1]))
    rows=bank("dev");rr=[]
    for r,_ in pool.imap(worker,[(row["name"],source,mode,None) for row in rows]):
        rr.append(r);log(out/"episodes.jsonl",r)
    totals=Counter()
    for r in rr:totals.update(r["diagnostics"])
    result=dict(success=sum(r["success"] for r in rr),steps=sum(r["steps"] for r in rr),
         diagnostics=totals,early=sum(r["early"] for r in rr),episodes=sha(out/"episodes.jsonl"),weights=sha(source))
    if phase=="RB04U":
        path,expected=ARCHIVE
        assert sha(path)==expected
        archive={r["name"]:r for r in lines(path)}
        keys=("moves","status","steps","refuels","repairs")
        result["archive_exact"]=sum(all(r[k]==archive[r["name"]][k] for k in keys) for r in rr)
    save(out/"summary.json",result)
    print(phase,result,flush=True)
    if phase=="RB04U" and result["archive_exact"]!=100:raise ValueError("G05 baseline discrepancy")

def train(phase,out,pool):
    pilot=phase=="RB02P"
    source=RUNS/("RB02P/initial.pt" if pilot else "RB02P/model.pt")
    if pilot:
        torch.manual_seed(8302);torch.save(Head().state_dict(),source)
    torch.cuda.set_per_process_memory_fraction(.6*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    net=load_head(source).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    first=1
    if not pilot:
        resume=torch.load(RUNS/"RB02P/resume.pt",map_location="cuda",weights_only=True)
        opt.load_state_dict(resume["adam"]);first=resume["update"]+1
    jobs=schedule(bank("train"))
    save(out/"inputs.json",dict(source=str(source),weights=sha(source),bank=BANKS["train"][1],schedule=jobs,first=first))
    for u in range(first,5 if pilot else 25):
        opt.zero_grad(set_to_none=True)
        panel=[];wins=0;err=0.;decisions=0
        for rec,data in pool.imap(worker,[(n,source,"J",seed) for n,seed in jobs[u-1]]):
            log(out/"episodes.jsonl",dict(update=u,**rec))
            wins+=rec["sampled"]["success"]
            if not data:continue
            x,p,mask,old,counts=data
            decisions+=int(counts.sum())
            for start in range(0,len(x),128):
                sl=slice(start,start+128)
                xx,prior,allowed,cc=[torch.as_tensor(z[sl],device="cuda") for z in (x,p,mask,counts)]
                lp=(net(xx,prior,allowed)/.8).log_softmax(-1)
                err=max(err,float(np.abs(lp.detach().exp().cpu().numpy()-old[sl]).max()))
                (-rec["advantage"]*(lp*cc).sum()/16).backward()
                if len(panel)<32:panel.append((xx[:24],prior[:24],allowed[:24],lp[:24].exp().detach()))
        before=[v.detach().clone() for v in net.parameters()]
        grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
        opt.step()
        delta=max(float((v.detach()-b).abs().max()) for v,b in zip(net.parameters(),before))
        with torch.no_grad():
            ds=[((net(xx,p,a)/.8).softmax(-1)-old).abs().amax(-1) for xx,p,a,old in panel]
            diff=torch.cat(ds) if ds else torch.zeros(1,device="cuda")
        peak=torch.cuda.max_memory_reserved()
        source=out/f"u-{u:02}.pt"
        torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},source)
        metric=dict(update=u,success=wins,gradient=grad,weight_delta=delta,changed_prob=int((diff>1e-8).sum()),
            max_probability_delta=float(diff.max()),peak=peak,decisions=decisions,cpu_cuda_error=err,weights=sha(source))
        log(out/"updates.jsonl",metric);print(phase,u,metric,flush=True)
        if peak>.6*1024**3 or err>5e-5:raise RuntimeError("Physical head diagnostic failed")
        if pilot and min(grad,delta,float(diff.max()))>0:break
        if pilot and u==4:raise RuntimeError("Four pilot batches without effect")
    (out/"model.pt").write_bytes(source.read_bytes())
    torch.save(dict(update=u,adam=opt.state_dict()),out/"resume.pt")
    save(out/"summary.json",dict(last=u,weights=sha(out/"model.pt"),peak=peak,episodes=sha(out/"episodes.jsonl")))

def main(phase):
    out=RUNS/phase;out.mkdir(exist_ok=False)
    try:
        split="train" if phase.startswith("RB02") else "dev"
        with multiprocessing.get_context("spawn").Pool(2,initializer=setup,initargs=(split,)) as pool:
            if split=="train":train(phase,out,pool)
            else:evaluate(phase,out,pool)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("RB04U","RB04M","RB04J","RB02P","RB02T","RB05J","RB05M"))
    main(parser.parse_args().phase)


