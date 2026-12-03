"""Test the frozen exit-distance probabilities on complete W9 rides outside the atlas label source."""
from collections import defaultdict
import json
import sys

import numpy as np
import torch

from audit_fuel_gradient import Board, Trip, goal_dist
from prepare_wave3 import HERE, ROOT, SURVEY, digest, encode, put

sys.path.insert(0,str(SURVEY))
from exit_distribution import features, trained, bounded_logits, tail


def report(records):
    a=np.array(records,float)
    target=a[:,0]>a[:,1]
    return dict(actions=len(a),exit_too_far=int(target.sum()),probability_mean=float(a[:,2].mean()),
                brier=float(np.mean((a[:,2]-target)**2)),brier_always_too_far=float(np.mean(~target)),
                weighted_travel_brier=float(np.mean((a[:,4]>a[:,1])!=target)),
                mae=float(np.mean(abs(a[:,3]-a[:,0]))),fixed_mae=float(np.mean(abs(a[:,4]-a[:,0]))),
                median_error=float(np.median(abs(a[:,3]-a[:,0]))))


def main():
    corpus=ROOT/"results/E-0016/sequence/spatial/large.jsonl"
    atlas={r["geometry"] for r in map(json.loads,corpus.read_bytes().splitlines()[:6000])}
    training=ROOT/"results/E-0016/data/train.jsonl"
    rows={r["name"]:r for r in map(json.loads,training.read_bytes().splitlines())}
    net,center,scale=trained();torch.set_num_threads(1);groups=defaultdict(list);seen=set()
    for split in ("fit","pick"):
        folder=SURVEY/"action-search"/"fuel-gradient"/split
        for path in sorted(folder.glob("*.0.json")):
            raw=json.loads(path.read_bytes());row=rows[raw["id"]]
            assert raw["geometry"]==row["geometry"] and row["geometry"] not in atlas|seen
            seen.add(row["geometry"])
            b=Board(row);true_b=goal_dist(b);commands=bytes.fromhex(raw["actions"]);trip=Trip(b)
            by_stage=defaultdict(list)
            for t,action in enumerate(commands):
                phase="after_service" if trip.services["F"] or trip.services["R"] else "before_service"
                by_stage[phase].append(t)
                if 0<=trip.f-b.lengths["F"][trip.p]<=1:by_stage["tight_fuel"].append(t)
                trip.step(action)
            assert trip.status==raw["outcome"]
            times=defaultdict(list)
            for phase,steps in by_stage.items():
                for j in np.unique(np.linspace(0,len(steps)-1,min(8,len(steps)),dtype=int)):
                    times[steps[j]].append(phase)
            trip=Trip(b)
            for t,act in enumerate(commands):
                _,x,y,f,h,fd,rd,_,_=trip.snapshot()
                if t in times:
                    w=b.width;memory=tuple(bytes(trip.memory[i:i+w]).decode() for i in range(0,len(trip.memory),w))
                    feats,cost=features(memory,(x,y),(b.goal%w,b.goal//w),fd,rd,f,h)
                    with torch.inference_mode():
                        pred=bounded_logits(net(((torch.from_numpy(feats)-center)/scale).clamp(-8,8)),
                                            torch.from_numpy(cost)).softmax(-1).numpy()
                    nextfuel=np.array([100 if q!=trip.p and b.tiles[q]=="F" else f-1 for q in b.table[trip.p]])
                    prob=tail(pred,cost,nextfuel);med=cost[:,0]+(pred.cumsum(1)>=.5).argmax(1)
                    for j,q in enumerate(b.table[trip.p]):
                        if q==trip.p:continue
                        item=(true_b[q],nextfuel[j],prob[j],med[j],cost[j,3])
                        groups["all"].append(item)
                        if act==j:groups["incumbent"].append(item)
                        for phase in times[t]:groups[phase].append(item)
                trip.step(act)
    assert len(seen)==180
    out=dict(maps=len(seen),geometries_shared_with_atlas=0,weights=digest(SURVEY/"exit-distribution.pt"),
             groups={k:report(v) for k,v in groups.items()})
    put(SURVEY/"exit-distribution-transfer.json",encode(out));print(out,flush=True)


if __name__=="__main__":
    main()
