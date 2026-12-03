"""Measure stateful early guidance offline and retain only public inputs for its student."""
import argparse
import json
import site
import sys

import numpy as np
import torch
from clone_wave4 import HERE, SOURCE, env_for, MOVES
from composed import late_scores
from global_atlas import parent
from goal_model import observed_input
from late_opportunities import advance
from maze.environment import Status

try:
    import scipy.sparse
except ImportError:
    sys.path.append(site.getusersitepackages())
from maze.two_step import two_step_controller

OUT=HERE/"tutor-demonstrations"
MODES=("first","first-service","early","urgent")


def episode(row, mode, reference):
    env=env_for(row)
    tutor=two_step_controller("unseen-return")
    pair=(None,None)
    moves=bytearray()
    tutoring=True
    censored=0
    images, masks, answers, originals, times=[],[],[],[],[]
    while env.status==Status.RUNNING:
        view=env.view
        if tutoring and (late_scores(view,pair,1) is not None or
                         mode in ("first-service","urgent") and (env.refuels or env.repairs)):
            tutoring=False
        if mode=="first" and not tutoring:
            assert moves==reference[:len(moves)]
            return None, (images,masks,answers,originals,times)
        q=parent().adjust(view,pair)
        own=int(q.argmax())
        action=own
        if tutoring:
            suggestion=MOVES.index(tutor.choose(view))
            allowed=q>-1e5
            if allowed.sum()>1 and allowed[suggestion]:
                image,perm=observed_input(view,pair)
                canonical=np.zeros(8,bool)
                canonical[perm]=allowed
                images.append(image[0]);masks.append(canonical);answers.append(perm[suggestion])
                originals.append(perm[own]);times.append(env.steps)
            else:
                censored+=int(not allowed[suggestion])
            slack=min(view.fuel-view.fuel_distance,2*view.health-1-view.repair_distance)
            if mode!="first" and (mode!="urgent" or slack<=3):
                action=suggestion
        if mode=="first":assert reference[env.steps]==action
        moves.append(action)
        pair=advance(env,action)
    return dict(actions=moves.hex(),outcome=env.status.name,censored=censored), (images,masks,answers,originals,times)


def measure(i,row):
    source=json.loads((HERE/"late-opportunity-data"/f"{i:05}.json").read_bytes())
    assert row["geometry"]==source["geometry"]
    ref=bytes.fromhex(source["base"]["actions"])
    records={}
    dataset={}
    for mode in MODES:
        run,samples=episode(row,mode,ref)
        records[mode]=source["base"] if mode=="first" else run
        for name,vals in zip(("image","mask","action","own","step"),samples):
            dataset[mode+"_"+name]=np.asarray(vals)
    stem=OUT/f"{i:05}"
    temp=stem.with_suffix(".partial.npz")
    np.savez_compressed(temp,geometry=row["geometry"],**dataset)
    temp.replace(stem.with_suffix(".npz"))
    temp=stem.with_suffix(".partial")
    temp.write_text(json.dumps(dict(geometry=row["geometry"],runs=records),separators=(",",":")),encoding="utf8")
    temp.replace(stem.with_suffix(".json"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("begin",type=int);p.add_argument("end",type=int)
    args=p.parse_args();assert 0<=args.begin<args.end<=400
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    rows=SOURCE.read_bytes().splitlines()
    for i in range(args.begin,args.end):
        if not (OUT/f"{i:05}.json").exists():
            measure(i,json.loads(rows[i]))
        if (i+1-args.begin)%20==0:print(i+1,flush=True)
