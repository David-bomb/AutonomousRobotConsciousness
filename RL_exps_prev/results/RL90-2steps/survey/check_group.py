"""Replay registered sibling trajectories, including every teacher suffix move, in the project simulator."""
from collections import Counter
import ctypes as ct
import json

import numpy as np

from branch_returns import sim
from goal_model import HERE, observed_input
from policy import MOVES
from maze.environment import Environment, Status
from maze.levels import Level
from spatial_model import ivec


def main():
    dataset=HERE/"group-returns"
    config=json.loads((dataset/"registration.json").read_bytes())
    lib=ct.CDLL(str(HERE/"vector_check.dll"))
    for name in ("vector_add","vector_reset","vector_observe","vector_step","vector_audit_start","vector_audit_trace"):
        getattr(lib,name).argtypes=getattr(sim.lib,name).argtypes
    lib.vector_world.argtypes=[ct.c_int]
    lib.vector_world.restype=ct.c_int
    lib.vector_audit_trace.restype=ct.c_int
    sim.lib=lib
    start,end=config["train"]
    rows=sim.maps(start,end-start)
    count=Counter()
    examples=[]
    for i in range(1,config["batches"]+1,19):
        with np.load(dataset/f"batch-{i:04}.npz") as logs:
            groups,siblings=config["groups"],config["siblings"]
            lib.vector_reset(groups,int(logs["seed"]))
            world=[lib.vector_world(j) for j in range(groups)]
            returns=logs["returns"].reshape(groups,siblings)
            contrast=np.flatnonzero(returns.max(1)!=returns.min(1))
            selected=sorted(set([0,groups-1]+contrast[:1].tolist()))
            spans=np.r_[0,logs["action_sizes"].cumsum()]
            for group in selected:
                row=rows[world[group]]
                level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
                for sibling in range(siblings):
                    j=group*siblings+sibling
                    lib.vector_audit_start(world[group])
                    env=Environment(level,health_period=2)
                    previous=(None,None)
                    for cmd in logs["actions"][spans[j]:spans[j+1]]:
                        assert env.status==Status.RUNNING
                        encoded,_,_=sim.observe(1)
                        x,perm=observed_input(env.view,previous)
                        assert np.array_equal(x,encoded)
                        terminal,_,steps=sim.step([cmd])
                        trace=np.empty(20000,np.int32)
                        n=lib.vector_audit_trace(trace,len(trace))
                        assert n==steps[0] and perm[trace[0]]==cmd
                        for a in trace[:n]:
                            previous=env.view.fuel_distance,env.view.repair_distance
                            env.step(MOVES[a])
                        assert bool(terminal[0])==(env.status!=Status.RUNNING)
                        count["assisted_suffixes"]+=n>1
                    assert env.steps==logs["physical_steps"][j]
                    assert (env.status==Status.SUCCESS)==(returns[group,sibling]==1)
                    count[env.status.name]+=1
                    count["physical_actions"]+=env.steps
                    examples.append([i,group,sibling,row["geometry"],env.status.name,env.steps])
    (HERE/"group-audit.json").write_text(json.dumps(dict(totals=dict(count),episodes=examples),indent=2))
    print(dict(count),flush=True)


if __name__=="__main__":main()
