from functools import lru_cache
import math
from common import Actor, BlindView, GAMMA, MOVES, Status, TEMP, bank, env_for, load_net, np, single, torch
from maze.grid import wave


def setup(split):
    global BANK,SPLIT
    torch.set_num_threads(1)
    BANK,SPLIT=bank(split),split


@lru_cache(maxsize=1)
def model(weights):
    return load_net(weights)


def privileged(env,d):
    f,h=env.fuel,env.health
    df,dr=env.view.fuel_distance,env.view.repair_distance
    drag=min(1.,max(0.,(d-f)/40))
    wear=min(1.,max(0.,(math.ceil(d/2)-h)/25))
    v=np.asarray((min(d/100,2),f/100,h/100,min((df or 0)/60,2),min((dr or 0)/60,2),
                  df is not None,dr is not None,drag,wear,min(env.steps/150,2)),np.float32)
    return v,-.35*min(d/100,1)-.18*drag-.18*wear


def render(rows):
    ordered=sorted(rows,key=lambda y:y[0])
    index=np.array([i for i,_,_ in ordered],dtype=np.int64)
    blocks=[np.stack(part) for part in zip(*(data for _,data,_ in ordered))]
    return index,blocks,np.stack([p for _,_,p in ordered])


@torch.inference_mode()
def rollout(task):
    name,weights,hard,serial=task
    train=serial is not None
    if train!=(SPLIT=="train"):
        raise ValueError("Unexpected split")
    row=BANK[name]
    env=env_for(row)
    actor=Actor(model(weights),hard)
    if train:
        rng=np.random.default_rng(np.random.SeedSequence([3902,serial,1]))
        thin=np.random.default_rng(np.random.SeedSequence([3902,serial,2]))
        distance={p:d for p,d,_ in wave(env.level.grid,[env.level.goal])}
    commands=[]
    outside=[]
    phis=[]
    critic=[]
    old_lp=[]
    samples=[]
    while env.status is Status.RUNNING:
        data=actor.encoder.encode(BlindView.observe(env.view))
        logits,keep=actor.net(*single(data),hard=hard)
        if train:
            lg=(logits[0]/TEMP).log_softmax(-1)
            prob=lg.exp().numpy().astype(np.float64)
            a=int(rng.choice(8,p=prob/prob.sum()))
            old_lp.append(float(lg[a]))
            v,phi=privileged(env,distance[env.position])
            critic.append(v)
            phis.append(phi)
            tick=env.steps
            if tick<256:
                samples.append((tick,data,prob.astype(np.float32)))
            else:
                j=int(thin.integers(tick+1))
                if j<256:
                    samples[j]=(tick,data,prob.astype(np.float32))
        else:
            a=int(logits[0].argmax())
        commands.append(str(a))
        outside.append(str(int(not keep[0,a])))
        env.step(MOVES[a])
        if not env.moved:
            raise RuntimeError(f"Illegal move on {name}")
    win=int(env.status is Status.SUCCESS)
    rec=dict(name=name,family=row["family"],status=env.status.name,success=win,steps=env.steps,
             refuels=env.refuels,repairs=env.repairs,moves="".join(commands),outside="".join(outside))
    if not train:
        return rec,None
    phis.append(0.)
    rewards=GAMMA*np.asarray(phis[1:])-np.asarray(phis[:-1])
    rewards[-1]+=win
    disc=GAMMA**np.arange(env.steps)
    error=abs(float(disc@rewards)+phis[0]-disc[-1]*win)
    if error>1e-8:
        raise ValueError("Potential does not telescope")
    index,blocks,old_prob=render(samples)
    rec.update(serial=serial,phi=phis,shaped=rewards.tolist(),old_lp=old_lp,telescoping_error=error,retained=len(index))
    return rec,(index,blocks,np.stack(critic),np.asarray(old_lp,np.float32),rewards.astype(np.float32),old_prob)
