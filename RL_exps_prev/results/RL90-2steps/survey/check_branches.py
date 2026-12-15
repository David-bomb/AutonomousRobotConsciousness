"""Independently replay a fixed sample of branched rollouts in maze.environment.Environment."""
import ctypes as ct
from collections import Counter
import json
import numpy as np
from branch_returns import OUT,sim
from spatial_model import ivec
from goal_model import HERE,observed_input
from policy import MOVES
from maze.environment import Environment,Status
from maze.levels import Level


def main():
    lib=ct.CDLL(str(HERE/"vector_check.dll"))
    for name in ("vector_add","vector_reset","vector_observe","vector_step"):
        getattr(lib,name).argtypes=getattr(sim.lib,name).argtypes
    lib.vector_world.argtypes=[ct.c_int];lib.vector_world.restype=ct.c_int
    lib.save_states.argtypes=[];lib.branch_states.argtypes=[ivec,ct.c_int]
    lib.vector_audit_trace.argtypes=[ivec,ct.c_int];lib.vector_audit_trace.restype=ct.c_int
    lib.audit_trace.argtypes=[ct.c_int]
    sim.lib=lib;rows=sim.maps(3200,3500)
    def start(row):
        level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
        return Environment(level,health_period=2)
    checked=Counter();examples=[]
    for epoch in range(0,180,12):
        with np.load(OUT/f"sample-{epoch:04}.npz") as z:
            roots=np.asarray(z["original"]);actions=np.asarray(z["actions"]);sizes=np.asarray(z["action_sizes"])
            spans=np.r_[0,np.cumsum(sizes)]
            # Four roots from the saved batch, including real different-outcome states where present.
            reward=z["terminal"];different=np.flatnonzero((reward==1).any(1)&(reward==0).any(1))
            wanted=np.unique(np.r_[different[:2],roots[0],roots[-1]])
            for root in wanted:
                lib.audit_trace(0);lib.vector_reset(len(reward),int(z["seed"]))
                def fresh():
                    return start(rows[lib.vector_world(int(root))]),(None,None)
                env,pair=fresh()
                for a in z["prefix"]:
                    x,mask,y=sim.observe(len(a));obs,perm=observed_input(env.view,pair)
                    assert np.array_equal(x[root],obs[0]);physical=int(np.where(perm==a[root])[0][0])
                    v=env.view;pair=v.fuel_distance,v.repair_distance;env.step(MOVES[physical])
                    term,_,_=sim.step(a)
                    if term[root]:env,pair=fresh()
                x,_,_=sim.observe(len(reward));assert np.array_equal(x[root],z["x"][root]);lib.save_states()
                from rescue_train import clone
                for j in np.flatnonzero(roots==root):
                    real=clone(env);pr=pair
                    lib.branch_states(np.array([root],np.int32),1);lib.audit_trace(1)
                    log=actions[spans[j]:spans[j+1]];ticks=0;term=np.array([0])
                    for a in log:
                        assert not term[0]
                        xx,_,_=sim.observe(1);obs,perm=observed_input(real.view,pr)
                        assert np.array_equal(xx,obs)
                        term,_,steps=sim.step([a]);trace=np.empty(20000,np.int32)
                        n=lib.vector_audit_trace(trace,len(trace))
                        assert n==steps[0] and perm[trace[0]]==a
                        for act in trace[:n]:
                            v=real.view;pr=v.fuel_distance,v.repair_distance;real.step(MOVES[act])
                        ticks+=n
                    assert term[0]!=0 and real.status!=Status.RUNNING
                    assert (real.status==Status.SUCCESS)==(reward[root,z["first"][j]]==1)
                    assert ticks==int(z["physical_steps"][j])
                    checked[real.status.name]+=1;checked["physical_actions"]+=ticks
                    examples.append([epoch,int(root),int(z["first"][j]),real.status.name,ticks])
    (HERE/"branches-audit.json").write_text(json.dumps(dict(totals=dict(checked),examples=examples),indent=2))
    print(checked,flush=True)


if __name__=="__main__":main()
