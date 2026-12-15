from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from policy_impl import HERE, OLD, base, module

# E39's PPO packer and GAE expect the original E39 common module.
prior_modules={k:sys.modules.get(k) for k in ("policy_impl","common")}
try:
    sys.modules["policy_impl"]=base
    c=module("rv55_common",OLD/"common.py")
    sys.modules["common"]=c
    pp=module("rv55_ppo",OLD/"ppo.py")
    roll=module("rv55_roll",OLD/"rollout.py")
finally:
    for k,m in prior_modules.items():
        if m is None:
            sys.modules.pop(k,None)
        else:
            sys.modules[k]=m
    sys.path.insert(0,str(HERE))
from maze.grid import wave
np,torch=c.np,c.torch
read,save,log,sha=c.read,c.save,c.log,c.sha
RUNS=HERE/"runs"
WIT=HERE.parent/"E-0020/train-t01/custodian/routes.jsonl"
WIT_HASH="c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9"


def setup(split):
    global BANK,WITNESSES
    torch.set_num_threads(1)
    BANK=c.bank(split)
    WITNESSES={}
    if split=="train":
        if sha(WIT)!=WIT_HASH:
            raise ValueError("T01 witness hash differs")
        WITNESSES={r["name"]:r["path"] for r in c.lines(WIT)}
        if set(WITNESSES)!=set(BANK):
            raise ValueError("T01 witness names differ")


@lru_cache(maxsize=1)
def net_for(path):
    return base.load_net(path)


def serial_order():
    names=list(c.bank("train"))
    return [names[i] for i in np.random.default_rng(5501).permutation(len(names))]


def boundary(env):
    v=base.BlindView.observe(env.view)
    payload=[v.memory,v.window,v.position,v.dx,v.dy,v.fuel_distance,v.repair_distance,
             v.last_move.name if v.last_move is not None else None,v.moved]
    return dict(view_sha=hashlib.sha256(json.dumps(payload,separators=(",",":")).encode()).hexdigest(),
                pos=env.position,fuel=env.fuel,health=env.health,steps=env.steps,parity=env.steps%2,
                remaining=env.limit-env.steps,refuels=env.refuels,repairs=env.repairs,status=env.status.name)


def prefix(env,path,cut):
    commands=[]
    if tuple(path[0])!=env.position or tuple(path[-1])!=env.level.goal:
        raise ValueError("Witness endpoints differ")
    for end in path[1:cut+1]:
        x,y=env.position
        move=next(m for m in base.MOVES if m.value==(end[0]-x,end[1]-y))
        env.step(move)
        if not env.moved or env.position!=tuple(end) or env.status is not c.Status.RUNNING:
            raise ValueError("T01 prefix no longer viable")
        commands.append(str(base.MOVES.index(move)))
    return "".join(commands)


@torch.inference_mode()
def collect(task):
    name,path,serial,fraction=task
    env=c.env_for(BANK[name])
    train=serial is not None
    if train!=bool(WITNESSES):
        raise ValueError("Split and task differ")
    if train:
        witness=WITNESSES[name]
        length=len(witness)-1
        cut=min(length-1,int(fraction*length))
        before=prefix(env,witness,cut)
        start=boundary(env)
        rng=np.random.default_rng(np.random.SeedSequence([5502,serial,1]))
        thin=np.random.default_rng(np.random.SeedSequence([5502,serial,2]))
        distance={p:d for p,d,_ in wave(env.level.grid,[env.level.goal])}
    actor=base.Actor(net_for(path))
    @lru_cache(maxsize=96)
    def evaluate(v):
        feat=actor.encoder.encode(v)
        logits=actor.net(*base.single(feat))[0][0]
        if not train:
            return int(logits.argmax())
        lp=(logits/c.TEMP).log_softmax(-1).numpy()
        prob=np.exp(lp.astype(np.float64))
        return feat,lp,prob/prob.sum()
    moves=[]; old=[]; critic=[]; phis=[]; samples=[]
    while env.status is c.Status.RUNNING:
        answer=evaluate(base.BlindView.observe(env.view))
        if train:
            feat,lp,prob=answer
            i=int(rng.choice(8,p=prob))
            priv,phi=roll.privileged(env,distance[env.position])
            critic.append(priv)
            phis.append(phi)
            old.append(float(lp[i]))
            tick=len(moves)
            slot=tick if tick<256 else int(thin.integers(tick+1))
            if slot<256:
                record=(tick,feat,prob.astype(np.float32))
                if tick<256: samples.append(record)
                else: samples[slot]=record
        else:
            i=answer
        moves.append(str(i))
        env.step(base.MOVES[i])
        if not env.moved:
            raise RuntimeError("Illegal physical action")
    win=int(env.status is c.Status.SUCCESS)
    row=dict(name=name,family=BANK[name]["family"],moves="".join(moves),steps=len(moves),
             status=env.status.name,success=win,refuels=env.refuels,repairs=env.repairs)
    if not train:
        return row,None
    phis.append(0.)
    reward=c.GAMMA*np.asarray(phis[1:])-np.asarray(phis[:-1])
    reward[-1]+=win
    t=len(moves)
    err=abs(float((c.GAMMA**np.arange(t))@reward)+phis[0]-c.GAMMA**(t-1)*win)
    assert err<1e-8 and t+len(before)==env.steps and t>=1
    ids,blocks,ps=roll.render(samples)
    row.update(serial=serial,depth=fraction,witness_length=length,prefix=before,boundary=start,
        physical_steps=env.steps,old_lp=old,phi=phis,shaped=reward.tolist(),retained=len(ids),telescoping_error=err)
    return row,(ids,blocks,np.stack(critic),np.asarray(old,np.float32),reward.astype(np.float32),ps)
