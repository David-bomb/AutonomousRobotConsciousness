"""Measure rescues in the repair-to-fuel leg under an observable public phase gate."""
import argparse
import json
import numpy as np
import torch
from clone_wave4 import HERE,SOURCE,env_for,MOVES
from late_opportunities import advance,follow,teacher,Status
from composed import late_scores
from global_atlas import parent
from goal_model import observed_input
from second_leg import active,initial_limit

OUT=HERE/"second-leg-data"


def sample(env,pair,actions,baseline,oracle,records):
    changes=[];prefix=len(actions)
    while env.status==Status.RUNNING and env.repairs and not env.refuels and late_scores(env.view,pair,1) is None:
        view=env.view;q=parent().adjust(view,pair);own=int(q.argmax());a=own
        if active(view):
            costs=oracle.scores(env);viable=costs<teacher.INF
            if viable.any():
                optimal=costs==costs.min();legal=q>-1e5
                if not viable[own]:
                    a=int(np.where(optimal,q,-np.inf).argmax());changes.append([env.steps,own,a])
                if legal.sum()>1:
                    obs,perm=observed_input(view,pair)
                    fuel=oracle.gradients(env)[:,0]==0
                    y=np.empty((8,3),np.uint8);y[perm]=np.stack((viable,optimal,fuel),1)
                    m=np.empty(8,bool);m[perm]=legal
                    prior=np.empty(8,np.float32);prior[perm]=np.clip(q-q.max(),-12,0)
                    records.append((obs[0],prior,m,y,perm[own],env.steps))
        actions.append(a);pair=advance(env,a)
    report=dict(prefix=prefix,early=actions.hex(),changes=changes,handed_off=env.status.name)
    if baseline is not None:
        if not changes:
            assert bytes.fromhex(baseline["actions"]).startswith(actions)
            complete=baseline
        else:
            assert baseline["outcome"]!="SUCCESS"
            tail=follow(env,pair);complete=dict(outcome=tail["outcome"],actions=actions.hex()+tail["actions"])
        report["base"]=baseline["outcome"];report["run"]=complete
    return report


def collect(i,row):
    recpath=HERE/"recovery-rollin"/f"{i:05}.json"
    pre=json.loads(recpath.read_bytes())
    assert row["geometry"]==pre["geometry"]
    assert max(row["fuel"],row["health"])<=initial_limit(len(row["grid"][0]),len(row["grid"]))
    local=[];arms={};oracle=None
    for mode in ("parent","pre-recovered"):
        if mode=="pre-recovered" and not pre["changes"]:
            arms[mode]=arms["parent"];continue
        env=env_for(row);pair=(None,None);actions=bytearray()
        if mode=="pre-recovered":
            for a in bytes.fromhex(pre["early"]):
                pair=advance(env,a);actions.append(a)
        else:
            while env.status==Status.RUNNING and not (env.refuels or env.repairs) and late_scores(env.view,pair,1) is None:
                a=int(parent().adjust(env.view,pair).argmax());actions.append(a);pair=advance(env,a)
        base=None
        if i<600:
            if mode=="parent":
                base=json.loads((HERE/"late-opportunity-data"/f"{i:05}.json").read_bytes())["base"]
            else:base=pre["run"]
        if oracle is None and env.repairs and not env.refuels:oracle=teacher.Teacher(env.level)
        arms[mode]=sample(env,pair,actions,base,oracle,local)
    out=OUT/f"{i:05}.npz";tmp=out.with_suffix(".partial.npz")
    names=("image","prior","mask","labels","own","steps")
    np.savez_compressed(tmp,geometry=row["geometry"],**{k:np.asarray([s[j] for s in local]) for j,k in enumerate(names)})
    tmp.replace(out)
    out=OUT/f"{i:05}.json";tmp=out.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(geometry=row["geometry"],arms=arms),separators=(",",":")),encoding="utf8")
    tmp.replace(out)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("begin",type=int);p.add_argument("end",type=int);a=p.parse_args()
    assert 0<=a.begin<a.end<=3000
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);rows=SOURCE.read_bytes().splitlines()
    for i in range(a.begin,a.end):
        if not (OUT/f"{i:05}.json").exists():collect(i,json.loads(rows[i]))
        if (i+1-a.begin)%100==0:print(i+1,flush=True)
