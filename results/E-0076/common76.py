"""Authorized data, seed selection and native evaluation for E76."""
import hashlib,json,re,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy_impl import BlindView,G,HERE,MOVES,Network,Policy,ROOT,augment
from maze.environment import Environment,Status
from maze.levels import Level

RUN=HERE/"runs";T01=ROOT/"results/E-0020/train-t01/train.jsonl";DEV=ROOT/"results/E-0018/data/dev.jsonl"
SPLIT=ROOT/"results/E-0047/runs/J01/split.json"
PUBLIC=ROOT/"results/E-0060/evaluation/proposed-public-names.json"
PIN={T01:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
     DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
     SPLIT:"3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a",
     PUBLIC:"5ad65decad0da3effb59fd580efec5f1b1279103b04cb9f430b0633ef9092e2a"}


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def save(p,obj):Path(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")
def read(p):return json.loads(Path(p).read_bytes())
def rows(p):return [json.loads(l) for l in Path(p).read_bytes().splitlines()]
def secure(p):
    if sha(p)!=PIN[p]:raise ValueError(p)
def panel():
    secure(SPLIT);secure(PUBLIC);groups={};allowed=set(sum(read(PUBLIC).values(),[]))
    for n,role in read(SPLIT).items():
        if role=="fit" and n in allowed:groups.setdefault(n.rsplit("-",2)[-2],[]).append(n)
    assert len(groups)==10 and all(len(a)==275 for a in groups.values())
    col=[sorted(group,key=lambda n:hashlib.sha256(("76001/"+n).encode()).digest()) for _,group in sorted(groups.items())]
    return {k:[v for group in zip(*(a[lo:hi] for a in col)) for v in group]
            for k,lo,hi in (("train",0,80),("diag",80,100),("rl",100,120))}
def fit(names):
    names=list(names);wanted=set(names);assert len(wanted)==len(names) and wanted<=set(sum(panel().values(),[]))
    secure(T01);found={}
    with T01.open("rb") as file:
        for raw in file:
            name=re.search(rb'"name"\s*:\s*"([^"]+)"',raw)[1].decode("ascii")
            if name in wanted:
                if name in found:raise ValueError(name)
                found[name]=json.loads(raw)
    if set(found)!=wanted:raise ValueError("missing public rows")
    return [found[n] for n in names]
def dev():
    secure(DEV);rr=rows(DEV);assert len(rr)==len({r["name"] for r in rr})==100
    return rr
def make(c):return Environment(Level.parse("\n".join([c["name"],f'{c["fuel"]} {c["health"]}',*c["grid"]])))
def model(path=None,arm="replay"):
    torch.set_num_threads(1);torch.manual_seed(76003);net=Network(arm)
    if path:net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net
def gpu():
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(min(1.,.45*2**30/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()
def cpu_state(m):return {k:v.detach().cpu() for k,v in m.state_dict().items()}
def summary(c,e,seq):
    return dict(name=c["name"],family=c["family"],status=e.status.name,success=int(e.status is Status.SUCCESS),
                steps=e.steps,refuels=e.refuels,repairs=e.repairs,moves="".join(map(str,seq)))
def stream(pool,fn,jobs,path):
    seq=[]
    with path.open("x",encoding="utf-8") as file:
        for r in pool.map(fn,jobs,chunksize=1):
            file.write(json.dumps(r)+"\n");file.flush();seq.append(r)
    return seq


def pure(c):
    agent=Policy(model());env=make(c);seq=[]
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);a=int(agent.raw(v)[1].argmax());env.step(MOVES[a]);seq.append(a)
    return summary(c,env,seq)


def episode(job):
    c,path,seed=job;agent=Policy(model(path));env=make(c);rng=np.random.default_rng(seed)
    seq=[];first=None;changes=0;samples=[];probs=[];rewards=[];accepted=0
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);x,prior,m=agent.inputs(v);z=agent.scores(v);base=int(prior.argmax())
        accepted+=int(x[0,58]>0)
        if seed is None:a=int(z.argmax())
        else:
            p=np.exp((z.astype(np.float64)-z.max())/.7);p[~m]=0;p/=p.sum();a=int(rng.choice(8,p=p))
            probs.append(p.astype(np.float32));samples.append((x,prior,m))
        if a!=base:
            changes+=1
            if first is None:first=env.steps
        seq.append(a);env.step(MOVES[a])
        if seed is not None:
            term=0 if env.status is Status.RUNNING else (1 if env.status is Status.SUCCESS else -.5)
            rewards.append(term-.0005*(env.steps<=150))
    r=summary(c,env,seq);r.update(first_change=first,changes=changes,accepted=accepted)
    if seed is None:return r
    ret=np.empty(len(seq),np.float32);val=0.
    for i in reversed(range(len(seq))):val=rewards[i]+.995*val;ret[i]=val
    r.update(seed=seed,reward=sum(rewards))
    return r,tuple(np.stack(v) for v in zip(*samples))+(np.array(seq,np.int64),np.stack(probs),ret)
