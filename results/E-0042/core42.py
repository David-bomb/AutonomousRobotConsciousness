"""Pinned scenes, common experiment utilities and physical rollout entry points."""
import copy,hashlib,json,random,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy_impl import HERE,ROOT,G,Z,GWEIGHTS,ZWEIGHTS,DIM,Model,Policy,MOVES,BlindView,legal,reveals
from maze.environment import Environment,Status
from maze.levels import Level

RUN=HERE/"runs";T01=ROOT/"results/E-0020/train-t01/train.jsonl";DEV=ROOT/"results/E-0018/data/dev.jsonl"
BANK={T01:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"}
GREF=G/"runs/G05-u12-dev.jsonl"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(s) for s in p.read_text(encoding="utf-8-sig").splitlines()]
def bank(p):
    assert sha(p)==BANK[p]
    return lines(p)
def key(v):
    previous=None if v.last_move is None else MOVES.index(v.last_move)
    data=(v.memory,v.window,v.position,v.dx,v.dy,v.fuel_distance,v.repair_distance,previous,v.moved)
    return hashlib.sha256(json.dumps(data,separators=(",",":")).encode("ascii")).digest()
def panel():
    by={}
    for c in bank(T01):by.setdefault(c["family"],[]).append(c)
    assert len(by)==10 and all(len(v)==800 for v in by.values())
    chosen=[]
    for f in sorted(by):
        rows=sorted(by[f],key=lambda c:hashlib.sha256(("42001:"+c["name"]).encode()).hexdigest())
        chosen.extend((c,"held" if i<10 else "fit") for i,c in enumerate(rows[:40]))
    return chosen
def make(c):return Environment(Level.parse("\n".join([c["name"],f'{c["fuel"]} {c["health"]}',*c["grid"]])))
def fresh(base):
    # The level and precomputed distance tables are read-only; reset creates a fresh CellMemory and counters.
    env=copy.copy(base);env.reset();return env
def model(path=None):
    torch.set_num_threads(1);torch.manual_seed(42004);m=Model()
    if path:m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return m
def gpu():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1.,.45*2**30/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()
def code_files():
    files=[HERE/n for n in ("policy_impl.py","experts42.py","core42.py","search42.py","learn42.py","runs.py",
                             "forced42.py","report42.py","hypothesis.md","protocol.md","review-response.md",
                             "evaluation/protocol-review.md")]
    files += [G/"guarded"/n for n in ("policy_impl.py","direction_base.py","route_base.py")]
    files += [GWEIGHTS,ZWEIGHTS,Z/"policy_impl.py",ROOT/"results/E-0018/policy.py",
              *(ROOT/"maze"/(n+".py") for n in ("environment","memory","grid","levels","interface"))]
    files += [ROOT/"results"/name for name in (
        "E-0024/policy_impl.py","E-0024/corridors.dll","E-0024/runs/L02/frozen.pt",
        "E-0027/policy_impl.py","E-0027/rooms.dll","E-0027/rooms.cpp","E-0027/runs/Q04T/u6.pt",
        "E-0021/gating/policy_impl.py","E-0021/gating/runs/H11-r1/tau-90.pt",
        "E-0021/barriers/policy_impl.py","E-0021/barriers/structures.py","E-0020/itinerary/policy_impl.py",
        "E-0021/conditional/route_base.py","E-0020/posterior/worlds.cpp",
        "E-0035/policy_impl.py","E-0035/runs/P03D/frozen.pt","E-0032/route_base.py",
        "E-0020/itinerary/runs/I02/frozen.pt","E-0021/learned-frontier/learned.dll",
        "E-0021/learned-frontier/learned.cpp","E-0021/frontier/frontier.cpp","E-0020/spatial/spatial.cpp")]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files if p.is_file()}

def student_episode(job):
    c,path,seed=job;agent=Policy(model(path));env=make(c);rng=np.random.default_rng(seed)
    rewards=[];acts=[];oldp=[];samples=[];seen=set();memory=None;repeats=0
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view)
        if memory!=v.memory:seen.clear();memory=v.memory
        repeats+=v.position in seen;seen.add(v.position)
        z=agent.scores(v)
        if seed is None:a=int(z.argmax())
        else:
            x,b,m=agent.inputs(v)
            prob=np.exp((z.astype(np.float64)-z.max())/.7);prob[~m]=0;prob/=prob.sum()
            a=int(rng.choice(8,p=prob));oldp.append(float(np.log(prob[a])));samples.append((x,b,m))
        acts.append(a);env.step(MOVES[a])
        term=0 if env.status is Status.RUNNING else (1 if env.status is Status.SUCCESS else -.5)
        rewards.append(term-.0005*(env.steps<=150))
    row=dict(name=c["name"],family=c["family"],moves="".join(map(str,acts)),steps=env.steps,
             status=env.status.name,success=int(env.status is Status.SUCCESS),
             refuels=env.refuels,repairs=env.repairs,stale_revisits=repeats)
    if seed is None:return row
    rr=np.zeros(len(rewards),np.float32);val=0.
    for i in reversed(range(len(rr))):
        val=rewards[i]+.995*val;rr[i]=val
    row.update(seed=seed,reward=sum(rewards))
    return row,tuple(np.stack(v) for v in zip(*samples))+(np.array(acts,np.int64),np.array(oldp,np.float32),rr)
