"""Пересчитать расписание и награды по первичным T01-журналам завершённых пакетов."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


HERE=Path(__file__).resolve().parent
BRANCH=HERE.parent
RUNS=BRANCH/"runs"
TRAIN=BRANCH.parent/"E-0020/train-t01/train.jsonl"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def order(until):
    assert digest(TRAIN)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    rows=[json.loads(line) for line in TRAIN.read_bytes().splitlines()]
    groups=[sorted(r["name"] for r in rows if r["family"]==f) for f in sorted({r["family"] for r in rows})]
    assert len(groups)==10 and all(len(g)==800 for g in groups)
    rng=np.random.default_rng(3902)
    result=[]
    while len(result)<until:
        groups_in_order=[rng.permutation(g) for g in groups]
        for i in range(800):
            result.extend(str(groups_in_order[j][i]) for j in rng.permutation(10))
    return result[:until]


def run(last):
    expected=order(last*32)
    seen=set()
    statuses=Counter()
    max_reward=max_tel=0.
    commands=total_retained=0
    for update in range(1,last+1):
        phase="P01p" if update==1 else ("P01s" if update<=8 else "P03")
        folder=RUNS/phase/f"u-{update:04}"
        m=read(folder/"metrics.json")
        assert all(m[key]==digest(folder/file) for key,file in
                   (("actor_sha256","actor.pt"),("resume_sha256","resume.pt"),("episodes_sha256","episodes.jsonl")))
        rows=[json.loads(line) for line in (folder/"episodes.jsonl").read_bytes().splitlines()]
        assert len(rows)==m["n_episodes"]==32
        win=steps=retained=0
        for i,r in enumerate(rows,(update-1)*32):
            assert r["name"]==expected[i] and r["serial"]==i
            n=r["steps"]
            assert len(r["moves"])==len(r["old_lp"])==len(r["shaped"])==n and set(r["moves"])<=set("01234567")
            assert len(r["phi"])==n+1 and r["phi"][-1]==0. and r["retained"]==min(n,256)
            assert np.isfinite(r["old_lp"]).all() and max(r["old_lp"])<1e-5
            phi=np.asarray(r["phi"],dtype=np.float64)
            rewards=np.asarray(r["shaped"],dtype=np.float64)
            terminal=float(r["status"]=="SUCCESS")
            derived=.997*phi[1:]-phi[:-1]
            derived[-1]+=terminal
            max_reward=max(max_reward,float(np.abs(derived-rewards).max()))
            max_tel=max(max_tel,abs(float(rewards@(.997**np.arange(n)))+phi[0]-(.997**(n-1))*terminal))
            seen.add(r["name"])
            win+=int(terminal)
            statuses[r["status"]]+=1
            steps+=n
            retained+=r["retained"]
        assert (win,steps,retained,len(seen))==(m["success"],m["steps"],m["n"],m["unique"])
        commands+=steps
        total_retained+=retained
    assert max_reward<1e-8 and max_tel<1e-8 and len(seen)==min(8000,len(expected))
    pilot=read(RUNS/"P01p/u-0001/metrics.json")
    output=dict(complete_updates=last,episodes=len(expected),unique_train_maps=len(seen),statuses=dict(statuses),
                commands=commands,retained=total_retained,max_reward_reconstruction_error=max_reward,
                max_discounted_telescoping_error=max_tel,pilot_pure_ppo_grad=pilot["pure_ppo_grad"],
                pilot_changed_prob=pilot["changed_prob"],pilot_changed_actions=pilot["changed_actions"],
                pilot_cpu_gpu_prob_difference=pilot["cpu_gpu_prob"],pilot_cpu_gpu_logp_difference=pilot["cpu_gpu_logp"])
    with (HERE/f"training-through-{last:04}.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(output,f,indent=2)
        f.write("\n")
    print(output)


if __name__=="__main__":
    run(int(sys.argv[1]))
