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
from rank import locate
from maze.environment import Environment, Status
from maze.grid import wave
from maze.levels import Level

RUNS=HERE/"runs"
BANKS={"train":(HERE.parent/"E-0020/train-t01/train.jsonl","ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"),
       "dev":(HERE.parent/"E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
ARCHIVE=(base.G.parent/"runs/G05-u12-dev.jsonl","ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44")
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

def schedule(rows):
    rng=np.random.default_rng(7002)
    bins=[rng.permutation(sorted(r["name"] for r in rows if r["family"]==f)) for f in sorted({r["family"] for r in rows})]
    assert len(bins)==10 and all(len(b)==800 for b in bins)
    return [[(str(b[u-1]),int(np.random.SeedSequence([7002,u,i]).generate_state(1)[0])) for i,b in enumerate(bins)] for u in range(1,41)]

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
    trace=[]; stats=Counter(); panel={}; segment_states=set(); segment_cells=set()
    previous_cell=None; prev_from_service=False
    min_drop=None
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
        legal,direct,cur,after,fallback=diag
        h=MOVES.index(v.last_move) if v.moved else None
        pos=v.position
        stats["repeat_state"]+=int((pos,h) in segment_states)
        stats["repeat_cell"]+=int(pos in segment_cells)
        segment_states.add((pos,h));segment_cells.add(pos)
        a=int(rng.choice(8,p=prob)) if seed is not None else int(logits.argmax())
        if seed is not None and m.sum()>1:
            if v not in panel:panel[v]=(x,p,m,prob,np.zeros(8,np.int32))
            panel[v][-1][a]+=1
        stats["exception"]+=int(fallback)
        stats["singleton"]+=int(m.sum()==1)
        stats["different_g05"]+=int(a!=p.argmax())
        stats["equal_rank_candidates"]+=int((legal & (after==cur)).sum())
        if prev_from_service:
            stats["departures_after_service"]+=1
            fld,pid,entry=locate(v)
            for variant in ("D","C"):
                stats["baseline_kept_after_service_"+variant]+=int(fld.options(pid,entry,variant)[0][p.argmax()])
        trace.append(str(a))
        env.step(MOVES[a])
        opened=v.memory!=env.view.memory
        goal=env.status is Status.SUCCESS
        stats["hit"]+=int(not env.moved)
        stats["goal_steps"]+=int(goal)
        stats["openings"]+=int(opened)
        if bool(direct[a])!=bool(opened or goal) and legal[a]:
            raise AssertionError("Predicted reveal/goal disagrees with actual observation")
        from_service=v.window[1][1] in "FR"
        if not opened and not goal and legal[a] and np.isfinite(cur) and np.isfinite(after[a]) and after[a]<cur:
            drop=int(cur-after[a])
            min_drop=drop if min_drop is None else min(min_drop,drop)
            stats["strict_descent"]+=1
        elif not opened and not goal:
            stats["without_descent"]+=1
            if mode!="U" and not fallback:raise AssertionError("Uncertified stationary-map move")
        if not opened and previous_cell==env.position and from_service:
            stats["service_return"]+=1
        previous_cell=None if opened else pos
        prev_from_service=from_service and not opened
        if opened:
            segment_states.clear();segment_cells.clear()
    r=dict(name=row["name"],family=row["family"],status=env.status.name,success=int(env.status is Status.SUCCESS),
           steps=env.steps,moves="".join(trace),refuels=env.refuels,repairs=env.repairs,diagnostics=stats,min_drop=min_drop,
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
    control,_=episode(row,RUNS/"DP01U/initial.pt","U",None,True)
    sample,data=episode(row,path,mode,seed,True)
    return dict(control=control,sampled=sample,advantage=sample["reward"]-control["reward"],seed=seed),data

def evaluate(phase,out,pool):
    if phase=="DP01U":
        torch.manual_seed(7001)
        torch.save(Head().state_dict(),out/"initial.pt")
    source=RUNS/("DP01U/initial.pt" if phase.startswith("DP01") else "DP02T/model.pt")
    mode=phase[-1]
    save(out/"inputs.json",dict(source=str(source),weights=sha(source),mode=mode,bank=BANKS["dev"][1]))
    rows=bank("dev");rr=[]
    for r,_ in pool.imap(worker,[(row["name"],source,mode,None) for row in rows]):
        rr.append(r);log(out/"episodes.jsonl",r)
    totals=Counter()
    for r in rr:totals.update(r["diagnostics"])
    result=dict(success=sum(r["success"] for r in rr),steps=sum(r["steps"] for r in rr),
         diagnostics=totals,early=sum(r["early"] for r in rr),episodes=sha(out/"episodes.jsonl"),weights=sha(source))
    if phase=="DP01U":
        path,expected=ARCHIVE
        assert sha(path)==expected
        archive={r["name"]:r for r in lines(path)}
        keys=("moves","status","steps","refuels","repairs")
        result["archive_exact"]=sum(all(r[k]==archive[r["name"]][k] for k in keys) for r in rr)
    save(out/"summary.json",result)
    print(phase,result,flush=True)
    if phase=="DP01U" and result["archive_exact"]!=100:raise ValueError("G05 baseline discrepancy")

def train(phase,out,pool):
    pilot=phase=="DP02P"
    source=RUNS/("DP01U/initial.pt" if pilot else "DP02P/model.pt")
    torch.cuda.set_per_process_memory_fraction(.6*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    net=load_head(source).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    first=1
    if not pilot:
        resume=torch.load(RUNS/"DP02P/resume.pt",map_location="cuda",weights_only=True)
        opt.load_state_dict(resume["adam"]);first=resume["update"]+1
    jobs=schedule(bank("train"))
    save(out/"inputs.json",dict(source=str(source),weights=sha(source),bank=BANKS["train"][1],schedule=jobs,first=first))
    for u in range(first,5 if pilot else 41):
        opt.zero_grad(set_to_none=True)
        panel=[];wins=0;err=0.;decisions=0
        for rec,data in pool.imap(worker,[(n,source,"D",seed) for n,seed in jobs[u-1]]):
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
                (-rec["advantage"]*(lp*cc).sum()/10).backward()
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
        split="train" if phase.startswith("DP02") else "dev"
        with multiprocessing.get_context("spawn").Pool(2,initializer=setup,initargs=(split,)) as pool:
            if split=="train":train(phase,out,pool)
            else:evaluate(phase,out,pool)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("DP01U","DP01C","DP01D","DP02P","DP02T","DP03D","DP03C","DP03U"))
    main(parser.parse_args().phase)
