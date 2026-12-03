"""Check directed-edge returns against autonomous target navigation in the native simulator."""
from collections import Counter
import json
import torch
from clone_wave4 import OUT as DEMOS
import numpy as np
from grouped_search import clone
from late_opportunities import advance
from rotor_returns import HERE,SOURCE,MOVES,Contact,env_for,teacher
from rotor_policy import select
from maze.environment import Status
from maze.grid import destination


def main():
    torch.set_num_threads(1)
    counts=Counter()
    raw=SOURCE.read_bytes().splitlines()
    for i in range(0,1400,29):
        row=json.loads(raw[i])
        env=env_for(row)
        solver=Contact(env)
        with np.load(DEMOS/f"{i:05}.npz") as z:prefix=z["actions"]
        pair=None,None
        for t,a0 in enumerate(prefix[:17]):
            if t in (0,3,9,16):
                view=env.view
                for a,m in enumerate(MOVES):
                    if destination(view.window,(1,1),m) is None:continue
                    for k in (0,1):
                        steps,site=solver.rollout(env.position,a,k)
                        cost=solver.remaining(site,steps,env.fuel,env.health,env.steps%2)
                        sim=clone(env)
                        act=a
                        for j in range(1,steps+1):
                            previous=advance(sim,act)
                            counts["physical_moves"]+=1
                            if sim.position in solver.sites:
                                assert j==steps and site==sim.position
                                counts["actual_contacts"]+=1
                                break
                            if sim.status!=Status.RUNNING:break
                            act=int(select(sim.view,previous,k)[0])
                        if sim.status==Status.SUCCESS:actual=steps
                        elif sim.status!=Status.RUNNING:actual=teacher.INF
                        else:
                            rest=min(solver.oracle.scores(sim))
                            actual=min(teacher.INF,steps+rest)
                        assert actual==cost,(row["name"],t,a,k,steps,site,actual,cost)
                        counts["branches"]+=1
            pair=advance(env,int(a0))
        counts["geometries"]+=1
    (HERE/"rotor-return-audit.json").write_text(json.dumps(counts,indent=2),encoding="utf8")
    print(dict(counts),flush=True)


if __name__=="__main__":main()
