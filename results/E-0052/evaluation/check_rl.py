"""Recompute the E52 pilot probability audit and PPO rollout metrics from saved records."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

EV = Path(__file__).resolve().parent
RUN = EV.parent / "runs"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def audit(stage):
    root = RUN/stage
    names = read(RUN/"D00/split.json")["rl"]
    assert len(set(names)) == len(names) == 150
    paired = [names[i::15] for i in range(15)]
    gen = np.random.default_rng(52004)
    schedule = [[(n, int(gen.integers(2**32))) for n in group] for group in paired]
    batches = range(1,2) if stage=="D04P" else range(2,16)
    result = {}
    for i in batches:
        rows = read(root/f"episodes-{i:02}.json")
        assert [(r["name"], r["seed"]) for r in rows] == schedule[i-1]
        assert len(rows) == len(set(r["family"] for r in rows)) == 10
        for r in rows:
            assert r["steps"] == len(r["moves"]) and set(r["moves"]) <= set("01234567")
            assert r["success"] == (r["status"]=="SUCCESS")
            reward = (1 if r["success"] else -.5) - .0005 * min(r["steps"],150)
            assert abs(reward-r["reward"]) < 1e-10
        used = sum(r["steps"] for r in rows)
        delta = read(root/f"delta-{i:02}.json")
        assert delta["steps"] == used and delta["peak_reserved"] <= .45 * 2**30
        result[i] = dict(episodes=10, commands=used, success=sum(r["success"] for r in rows),
                         stops=dict(Counter(r["status"] for r in rows)), delta=delta["probability"],
                         episodes_sha256=sha(root/f"episodes-{i:02}.json"))
        if i==1:
            with np.load(root/"sampled-probabilities.npz",allow_pickle=False) as z:
                actions, p, legal, old = (z[k] for k in ("actions","p","legal","logp"))
                assert p.shape == legal.shape == (used,8)
                assert np.isfinite(p).all() and (p[~legal]==0).all() and (p>=0).all()
                assert np.allclose(p.sum(1),1) and legal[np.arange(used),actions].all()
                path = np.fromiter((int(a) for r in rows for a in r["moves"]),dtype=int)
                assert np.array_equal(path,actions)
                discrepancy = float(np.max(np.abs(np.log(p[np.arange(used),actions])-old)))
                assert discrepancy < 2e-6
            with np.load(root/"first-step-panel.npz",allow_pickle=False) as z:
                before,after = z["before"],z["after"]
                assert before.shape==after.shape==(min(128,used),8)
                assert np.allclose(before,p[:len(before)],atol=2e-5,rtol=2e-5)
                assert np.allclose(after.sum(1),1)
                change = float(np.max(np.abs(before-after)))
                flips = int((before.argmax(1)!=after.argmax(1)).sum())
            first = read(root/"first-step.json")
            assert first["probability"] == change and first["flips"] == flips
            assert min(change,first["weight"],first["gradient"],delta["probability"],delta["weight"])>0
            assert first["peak_reserved"] <= .45 * 2**30
            result[i].update(sampled_logp_max_error=discrepancy,first_step_delta=change,first_step_flips=flips,
                             actual_panel_sha256=sha(root/"first-step-panel.npz"))
    assert read(root/"timing.json")["complete"]
    with (EV/(stage+"-audit.json")).open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
        file.write("\n")
    print(stage, sum(r["commands"] for r in result.values()), "commands", flush=True)


if __name__=="__main__":
    stage=sys.argv[1]
    if stage not in ("D04P","D04T"):
        raise ValueError(stage)
    audit(stage)
