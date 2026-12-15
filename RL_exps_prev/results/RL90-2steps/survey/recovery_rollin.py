"""Collect on-policy early rescue demonstrations with the minimum immediate safety intervention."""
import argparse
import json
import numpy as np
import torch
from clone_wave4 import HERE,SOURCE,env_for,MOVES
from composed import late_scores
from global_atlas import parent
from goal_model import observed_input
from late_opportunities import advance,follow,teacher,Status

OUT=HERE/"recovery-rollin"


def collect(i,row):
    env=env_for(row);oracle=teacher.Teacher(env.level)
    paired=None
    if i<600:
        record=json.loads((HERE/"late-opportunity-data"/f"{i:05}.json").read_bytes())
        assert record["geometry"]==row["geometry"]
        paired=record["base"]
    images=[];masks=[];safe=[];best=[];priors=[];costs=[];edited=[];clock=[]
    actions=bytearray();pair=(None,None);changes=[]
    while env.status==Status.RUNNING and not (env.refuels or env.repairs):
        v=env.view
        if late_scores(v,pair,1) is not None:break
        q=parent().adjust(v,pair);own=int(q.argmax())
        scores=oracle.scores(env)
        viable=scores<teacher.INF
        assert viable.any(),(i,env.steps,actions.hex())
        # Preserve the incumbent whenever it still admits a physical route to B.
        # Break a tie between shortest rescue moves by its ordinary policy score.
        rescue=not bool(viable[own])
        a=int(np.where(scores==scores.min(),q,-np.inf).argmax()) if rescue else own
        assert viable[a]
        if rescue:changes.append([env.steps,own,a])
        if paired and not changes:assert own==bytes.fromhex(paired["actions"])[env.steps]
        legal=q>-1e5
        if legal.sum()>1:
            raw,perm=observed_input(v,pair)
            images.append(raw[0]);cl=np.empty(8,bool);cl[perm]=legal;masks.append(cl)
            vs=np.empty(8,bool);vs[perm]=viable;safe.append(vs)
            bs=np.empty(8,bool);bs[perm]=scores==scores.min();best.append(bs)
            cq=np.empty(8,np.float32);cq[perm]=np.clip(q-q.max(),-12,0);priors.append(cq)
            cv=np.empty(8,np.uint8);cv[perm]=np.clip(scores.astype(np.int64)-int(scores.min()),0,50)
            costs.append(cv);edited.append(rescue);clock.append(env.steps)
        actions.append(a);pair=advance(env,a)
    early=actions.hex()
    result=dict(geometry=row["geometry"],early=early,changes=changes,stage=env.status.name,
                first_refuel=env.refuels,first_repair=env.repairs,early_steps=env.steps)
    if paired:
        if not changes:
            assert bytes.fromhex(paired["actions"]).startswith(actions)
            verified=paired
        else:
            assert paired["outcome"]!="SUCCESS"
            tail=follow(env,pair)
            verified=dict(outcome=tail["outcome"],actions=early+tail["actions"])
        result.update(base=paired["outcome"],run=verified)
    path=OUT/f"{i:05}.npz";tmp=path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,image=images,mask=masks,safe=safe,best=best,prior=priors,cost=costs,
                        edited=edited,step=clock,geometry=row["geometry"])
    tmp.replace(path)
    out=OUT/f"{i:05}.json";tmp=out.with_suffix(".partial")
    tmp.write_text(json.dumps(result,separators=(",",":")),encoding="utf8");tmp.replace(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("begin",type=int);parser.add_argument("end",type=int)
    a=parser.parse_args();assert 0<=a.begin<a.end<=6000
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);rows=SOURCE.read_bytes().splitlines()
    for i in range(a.begin,a.end):
        if not (OUT/f"{i:05}.json").is_file():collect(i,json.loads(rows[i]))
        if (i+1-a.begin)%100==0:print(i+1,flush=True)
