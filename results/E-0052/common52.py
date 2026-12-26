"""Allowlisted T01-fit and E18-dev preparation. No privileged solver is imported here."""
import hashlib
import json
from pathlib import Path
import random
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy_impl import BASE,BASE_SHA,BlindView,E47,Head,HERE,MOVES,Policy,ROOT,load_policy
from maze.environment import Environment,Status
from maze.levels import Level

RUN=HERE/"runs"
T01=ROOT/"results/E-0020/train-t01/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
SPLIT=E47/"runs/J01/split.json"
TRACK=ROOT/"results/E-0041/runs/Y01L/labels.jsonl"
PIN={T01:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
     DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
     SPLIT:"3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a",
     TRACK:"87501d22495b31f995a2e8dff2998bbe3e97a529563d865786826dffe44b8b69"}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def save(p,obj):Path(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")
def read(p):return json.loads(Path(p).read_bytes())
def rows(p):return [json.loads(l) for l in Path(p).read_bytes().splitlines()]
def secure(p):
    if p not in PIN or sha(p)!=PIN[p]:raise ValueError(p)
def selected(p,names,keys):
    secure(p)
    # The complete T01 file is hashed as released. Parse payloads only for names explicitly assigned to fit.
    import re
    wanted=set(names);found={}
    with p.open("rb") as f:
        for raw in f:
            match=re.search(rb'"name"\s*:\s*"([^"]+)"',raw)
            if not match:raise ValueError("missing name")
            name=match[1].decode("ascii")
            if name in wanted:
                if name in found:raise ValueError(name)
                r=json.loads(raw);found[name]={k:r[k] for k in keys}
    if set(found)!=wanted:raise ValueError(p)
    return found
def panel():
    secure(SPLIT);roles=read(SPLIT);groups={}
    for n,role in roles.items():
        if role=="fit":groups.setdefault(n.rsplit("-",2)[-2],[]).append(n)
    assert len(groups)==10 and all(len(a)==720 for a in groups.values())
    lists={k:[] for k in ("audit","one","two","rl","long")}
    extended=[]
    for f,names in sorted(groups.items()):
        names.sort(key=lambda n:hashlib.sha256(("52001/"+n).encode()).digest())
        for part,lo,hi in (("audit",10,14),("one",14,26),("two",26,38),("rl",38,53)):
            lists[part].extend(names[lo:hi])
        extended.append(names[53:153])
    lists["long"]=[n for group in zip(*extended) for n in group]
    assigned=[n for seq in lists.values() for n in seq]
    replay=read(RUN/"D-REPLAY/maps.json")["names"]
    assert len(assigned)==len(set(assigned))==1430 and len(set(replay))==100 and set(replay).isdisjoint(assigned)
    return lists
def fit(part):
    names=panel()[part]
    data=selected(T01,names,("name","family","grid","fuel","health"))
    return [data[n] for n in names]
def paths(cases):return selected(TRACK,[c["name"] for c in cases],("path",))
def dev():
    secure(DEV);data=rows(DEV);assert len(data)==100
    return data
def env_for(c):
    return Environment(Level.parse("\n".join([c["name"],f'{c["fuel"]} {c["health"]}',*c["grid"]])))
def head(path=None):
    torch.set_num_threads(1);torch.manual_seed(52002);m=Head()
    if path:m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return m
def state_cpu(m):return {k:v.detach().cpu() for k,v in m.state_dict().items()}
def gpu():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1.,.45*2**30/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()
def logrow(c,env,actions):
    return dict(name=c["name"],family=c["family"],moves="".join(map(str,actions)),steps=env.steps,
                status=env.status.name,success=int(env.status is Status.SUCCESS),refuels=env.refuels,repairs=env.repairs)
def stream(pool,fn,jobs,p):
    rr=[]
    with p.open("x",encoding="utf-8") as f:
        for r in pool.map(fn,jobs,chunksize=1):
            f.write(json.dumps(r)+"\n");f.flush();rr.append(r)
    return rr
def physical(job):
    c,path,seed=job;agent=Policy(head(path));env=env_for(c);actions=[];rewards=[];prior=[];samples=[];probabilities=[]
    rng=np.random.default_rng(seed)
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);z=agent.scores(v)
        if seed is None:a=int(z.argmax())
        else:
            x,b,m=agent.inputs(v)
            prob=np.exp((z.astype(np.float64)-z.max())/.7);prob[~m]=0;prob/=prob.sum()
            a=int(rng.choice(8,p=prob));prior.append(np.log(prob[a]));samples.append((x,b,m))
            probabilities.append(prob.astype(np.float32))
        env.step(MOVES[a]);actions.append(a)
        if seed is not None:
            term=0 if env.status is Status.RUNNING else (1 if env.status is Status.SUCCESS else -.5)
            rewards.append(term-.0005*(env.steps<=150))
    r=logrow(c,env,actions)
    if seed is None:return r
    ret=np.empty(len(actions),np.float32);val=0.
    for i in reversed(range(len(actions))):val=rewards[i]+.995*val;ret[i]=val
    r.update(seed=seed,reward=sum(rewards))
    return r,tuple(np.stack(v) for v in zip(*samples))+(np.array(actions,np.int64),np.array(prior,np.float32),ret,np.stack(probabilities))
