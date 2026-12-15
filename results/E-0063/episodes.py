from collections import Counter
import numpy as np
import torch

from common import environment
from inference import legal_moves
from maze.environment import Status
from metrics import diagnostic
from policy_impl import BlindView,MOVES,Policy


def refuse(v):
    if v.last_move is None:
        return "start"
    if not v.moved:
        return "blocked"
    if max(abs(v.dx),abs(v.dy))<=1:
        return "goal_window"
    if not any(d is not None and 1<=d<=8 for d in (v.fuel_distance,v.repair_distance)):
        return "no_near_station"
    if legal_moves(v.memory,*v.position).sum()<2:
        return "one_legal"
    return "inconsistent"


def episode(row,net,mode,*,rng=None,measure=False,verify_initial=False):
    scene = environment(row)
    actor = Policy(net,mode)
    moves,diagnostics,samples = [],[],[]
    old = None
    agrees = True
    ever = False
    changed = 0
    refused = Counter()
    while scene.status is Status.RUNNING:
        v = BlindView.observe(scene.view)
        f,prior,mask,base,info = actor.encode(v)
        if rng is None:
            a = MOVES.index(actor(v))
            if verify_initial:
                analytic = base if info is None else info[3][mode=="conditional"]
                assert a==analytic
        elif info is None:
            a = base
        else:
            args = [torch.as_tensor(z,device="cuda") for z in (f,prior,mask)]
            with torch.no_grad():
                prob = (net(*args)/.7).softmax(-1).cpu().numpy().astype(float)
            a = int(rng.choice(8,p=prob/prob.sum()))
            samples.append((f,prior,mask,a,scene.steps))
        if measure and info is not None:
            diagnostics.append(diagnostic(scene.steps,v,old,info,agrees,ever))
        if measure and info is None:
            refused["off" if mode=="off" else refuse(v)] += 1
        agrees = a==base
        changed += not agrees
        ever |= not agrees
        old = v
        moves.append(str(a))
        scene.step(MOVES[a])
    return (dict(name=row["name"],family=row["family"],status=scene.status.name,success=int(scene.status is Status.SUCCESS),
                 moves="".join(moves),steps=scene.steps,refuels=scene.refuels,repairs=scene.repairs,
                 reward=int(scene.status is Status.SUCCESS)-.001*min(scene.steps,200),changed=int(changed),
                 refused=refused,diagnostics=diagnostics),samples)
