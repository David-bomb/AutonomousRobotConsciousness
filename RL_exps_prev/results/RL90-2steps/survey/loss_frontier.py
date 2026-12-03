"""Find the first action that forfeits a feasible finish along real wave4 training traces."""
import argparse
from collections import Counter
from importlib import import_module
import json
import os

import numpy as np
import torch

from clone_wave4 import HERE, MOVES, OUT, SOURCE, env_for, observed_input
from composed import correction, early_score, late_scores
from grouped_search import clone
from maze.environment import Status
from maze.grid import destination

teacher = import_module("results.RL-2steps.shared.teacher")
DEST = HERE / "loss-frontier-data"


def trace(index, row):
    env = env_for(row)
    oracle = teacher.Teacher(env.level)
    pair = (None, None)
    with np.load(OUT / f"{index:05}.npz") as z:
        actions = z["actions"]
        assert str(z["geometry"]) == row["geometry"]
    samples = []
    first_loss = None
    for t, a in enumerate(actions):
        v = env.view
        scores = oracle.scores(env)
        viable = scores < teacher.INF
        if not viable.any():
            assert t == 0, (index,t)
            break
        legal = np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
        assert legal[a] and not np.any(viable & ~legal)
        if legal.sum() > 1:
            x, perm = observed_input(v,pair)
            m = np.empty(8, dtype=bool)
            y = np.empty(8, dtype=bool)
            m[perm], y[perm] = legal, viable
            samples.append((t,int(perm[a]),x[0].copy(),m,y))
        if not viable[a]:
            first_loss = t
            assert samples and samples[-1][0] == t
            break
        pair = v.fuel_distance,v.repair_distance
        env.step(MOVES[a])
    return actions, samples, first_loss


def measure(env, pair, action):
    logfile = bytearray([action])
    previous = (env.view.fuel_distance,env.view.repair_distance)
    env.step(MOVES[action])
    while env.status == Status.RUNNING:
        v = env.view
        q = late_scores(v,previous,1)
        is_late = q is not None
        if not is_late:
            q = early_score(v,previous)
        a = int(correction().adjust(v,previous,q,is_late).argmax())
        logfile.append(a)
        previous = v.fuel_distance,v.repair_distance
        env.step(MOVES[a])
    return dict(status=env.status.name, actions=logfile.hex())


def branch(row, actions, times, first_loss):
    env = env_for(row)
    pair = (None,None)
    branches = {}
    for t,a in enumerate(actions):
        v = env.view
        if t in times:
            _,perm = observed_input(v,pair)
            alternatives = {}
            for k,m in enumerate(MOVES):
                if destination(v.window,(1,1),m) is not None:
                    alternatives[int(perm[k])] = measure(clone(env),pair,k)
            assert alternatives[int(perm[a])]["status"] != "SUCCESS", (row["name"],t,first_loss)
            branches[t] = alternatives
        if t >= first_loss:
            break
        pair = v.fuel_distance,v.repair_distance
        env.step(MOVES[a])
    return branches


def collect(start, count, with_branches):
    torch.set_num_threads(1)
    dest = DEST/("branches" if with_branches else "states")
    dest.mkdir(exist_ok=True,parents=True)
    raw = SOURCE.read_bytes().splitlines()
    assert start >= 0 and start+count <= 2000
    totals = Counter()
    for i in range(start,start+count):
        path = dest/f"{i:05}.npz"
        if path.exists():
            continue
        row = json.loads(raw[i])
        actions, samples, lost = trace(i,row)
        if with_branches:
            candidates = [s[0] for s in samples]
            times = set(candidates[-1-j] for j in (0,1,2,4) if len(candidates)>j)
            records = {} if lost is None else branch(row,actions,times,lost)
            payload = dict(geometry=row["geometry"], loss=lost, records=records)
            path.with_suffix(".json").write_text(json.dumps(payload),encoding="utf8")
            totals["branched_states"] += len(records)
        else:
            records = {}
        n = len(samples)
        positions = np.array([s[0] for s in samples],np.int32)
        # At a handover, whether a later failure will occur is unknown. Censor the final two/eight steps.
        hazard = np.full((n,2),-1,np.int8)
        for k,h in enumerate((2,8)):
            if lost is not None:
                hazard[:,k] = lost-positions < h
            else:
                hazard[positions+h<=len(actions),k] = 0
        outcomes = np.full((n,8),-1,np.int8)
        for j,t in enumerate(positions):
            for act, result in records.get(int(t),{}).items():
                outcomes[j,act] = int(result["status"]=="SUCCESS")
        tmp = path.with_suffix(f".{os.getpid()}.npz")
        np.savez_compressed(tmp,x=[s[2] for s in samples],m=[s[3] for s in samples],
                            y=[s[4] for s in samples],a=[s[1] for s in samples],h=hazard,
                            t=positions,returns=outcomes,loss=-1 if lost is None else lost,geometry=row["geometry"])
        tmp.replace(path)
        totals.update(dict(maps=1,samples=n,losses=lost is not None))
        if (i+1-start)%50 == 0:
            print(i+1,dict(totals),flush=True)
    print(dict(totals),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--count",type=int,default=2000)
    parser.add_argument("--branches",action="store_true")
    args=parser.parse_args()
    collect(args.start,args.count,args.branches)
