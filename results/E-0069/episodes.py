from dataclasses import replace
from datetime import datetime,timezone
import numpy as np
from common import append
from policy_impl import BlindView,MOVES,Policy
from maze.environment import Environment,Status


def drive(out,call_id,lev,*,actor=None,stocks=None,noise=None,tape=None,measure=False):
    if stocks is not None:
        lev = replace(lev,fuel=int(stocks[0]),health=int(stocks[1]))
    append(out/"calls.jsonl",dict(id=call_id,name=lev.title,fuel=lev.fuel,health=lev.health,
                                 time=datetime.now(timezone.utc).isoformat()))
    scene = Environment(lev)
    moves,events,decisions = [],[],[]
    changed = active = 0
    while scene.status is Status.RUNNING:
        t = scene.steps
        if tape is not None:
            a = int(tape[t])
        else:
            v = BlindView.observe(scene.view)
            greedy,cdf = actor.output(v)
            a = greedy if noise is None or cdf is None else int(np.searchsorted(cdf,noise[t],side="right"))
            f,p,m,base = actor.encode(v)
            assert m[a]
            changed += a!=base
            active += cdf is not None
            if measure and cdf is not None:
                decisions.append((f,p,m,a,t))
        scene.step(MOVES[a])
        x,y = scene.position
        c = lev.grid[y][x] if scene.moved else "#"
        events.append(c if c in "FRB#" else ".")
        moves.append(str(a))
    r = dict(id=call_id,name=lev.title,fuel=lev.fuel,health=lev.health,moves="".join(moves),
             events="".join(events),steps=scene.steps,status=scene.status.name,success=int(scene.status is Status.SUCCESS),
             refuels=scene.refuels,repairs=scene.repairs,changed=int(changed),active=active)
    append(out/"episodes.jsonl",r)
    return r,decisions
