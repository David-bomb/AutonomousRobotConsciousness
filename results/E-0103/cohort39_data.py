"""Один неизменный набор собственных поездок для сравнения способов обновления GRPO."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from early_family39 import LEADER
from frontier_data import FOLDER
from leader39_recoverability import OUT as PROFILE
from orientation_exploration import collect
from policy_impl import SIDE, batch, encode
from protocol import HERE, course, digest, read
from second_policy_decisions import save
from train_policy_drift import network

OUT = HERE / "cohort39"
SIZES = (10, 50, 200)


def register(rows):
    families = defaultdict(list)
    for row in rows:
        assert "train" in row["name"]
        families[row["family"]].append(row["task_id"])
    assert len(rows) == len({r["geometry"] for r in rows}) == 960 and len(families) == 10
    order = [sorted(families[f], key=lambda tid: sha256(("cohort39-v1/"+tid).encode()).digest())
             for f in sorted(families)]
    ids = [column[j] for j in range(20) for column in order]
    spec = dict(code=digest(Path(__file__)), collector=digest(HERE/"orientation_exploration.py"),
                seed="E103-cohort39-v1", source=digest(LEADER/"weights.pt"), native=digest(FOLDER/"train.json"),
                calibration=digest(PROFILE/"result.json"), temperature=.25, ids=ids, sizes=SIZES,
                design="Before screening outcomes use a stable hash per original train geometry and balance all ten "
                       "families in nested 10/50/200 banks. Use the first eight archived sampled rides of the fixed "
                       "online39 collector plus 24 independent new rides of that same frozen policy per parent. "
                       "Keep its separate earlier confirmation eight out of fitting. Replay every original command, "
                       "retain compact public inputs and collection-policy log probabilities. G16 splits each fixed "
                       "32 into two original groups; G32 uses one original group. Rewards, maps and all 32 rides match. "
                       "Collect no new held or dev trajectories for preparation. Pre-register fitting before selection. "
                       "Run fixed-data GRPO preparation if >=20 of 200 parents have both terminal outcomes. "
                       "Only subsequent native online transfer qualifies for the target.")
    course.register(OUT/"data-registration.json",spec)
    return spec


@torch.inference_mode()
def pack(net,row,tapes):
    states,lookup,ids,actions=[],{},[],[]
    for tape in tapes:
        env=course.CourseRide(row)
        for t,cmd in enumerate(tape["commands"]):
            view=env.view()
            if view not in lookup:
                lookup[view]=len(states)
                states.append(encode(view))
            ids.append(lookup[view])
            actions.append(int(cmd))
            assert env.step(int(cmd))[1]==(t+1==tape["steps"])
        assert env.record()==tape
    lp=torch.cat([(net(*batch(states[i:i+32],"cpu"))/.25).log_softmax(1)
                  for i in range(0,len(states),32)]).numpy()
    grids=np.zeros((len(states),SIDE,SIDE),np.uint8)
    for i,(grid,_,_) in enumerate(states):
        grids[i,:grid.shape[0],:grid.shape[1]]=grid
    assert grids.max()<16 and np.allclose(np.exp(lp).sum(1),1.,atol=2e-6)
    return dict(packed_grid=grids[:,:,::2]|(grids[:,:,1::2]<<4),geometry=np.asarray([s[1] for s in states],np.int16),
                local=np.asarray([s[2] for s in states],np.float32),logp=lp,state=np.asarray(ids,np.int32),
                action=np.asarray(actions,np.uint8),length=np.asarray([t["steps"] for t in tapes],np.int32),
                reward=np.asarray([t["actual_return"] for t in tapes],np.float64))


def main():
    torch.set_num_threads(1)
    rows={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    reg=register(list(rows.values()))
    archive=read(PROFILE/"result.json")["labels"]
    net=network(LEADER/"weights.pt")
    totals=Counter()
    sums={}
    shards=[]
    for n,tid in enumerate(reg["ids"],1):
        if (HERE/"verified-target.json").exists(): return
        row=rows[tid]
        source=PROFILE/"sampled"/(tid+".json")
        dest=OUT/"rides"/(tid+".json")
        shard=OUT/"packed"/(tid+".npz")
        receipt=shard.with_suffix(".json")
        assert digest(source)==archive[tid]["tape"]
        if not dest.exists():
            course.register(dest,collect(net,row,[f"E103-cohort39-v1/{tid}/{i}" for i in range(24)]))
        tapes=read(source)[:8]+read(dest)
        assert len(tapes)==32
        if not receipt.exists():
            arrays=pack(net,row,tapes)
            save(shard,arrays)
            wins=sum(t["success"] for t in tapes)
            course.register(receipt,dict(task=tid,sha=digest(shard),prior=digest(source),fresh=digest(dest),
                counts=dict(parents=1,mixed=int(0<wins<32),wins=wins,rides=32,states=len(arrays["logp"]),
                            commands=len(arrays["action"]),new_commands=sum(t["steps"] for t in tapes[8:]))))
        p=read(receipt)
        assert p["sha"]==digest(shard) and p["prior"]==digest(source) and p["fresh"]==digest(dest)
        totals.update(p["counts"])
        shards.append(dict(task=tid,sha=p["sha"],receipt=digest(receipt)))
        if n in SIZES:
            sums[str(n)]=dict(totals)
            print("Fixed policy sample",n,dict(totals),flush=True)
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),shards=shards,
                    totals=sums,eligible=totals["mixed"]>=20))


if __name__=="__main__":
    main()
