"""Audit E65 source splits, supervised labels, physical returns and registered comparisons from primary records."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BR = HERE.parent
R = BR.parent
RUN = BR/"runs"
TRAIN = R/"E-0020/train-t01/train.jsonl"
WIT = R/"E-0020/train-t01/custodian/routes.jsonl"
MOVE = [(0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1)]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def pools():
    assert sha(TRAIN) == "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    collection = rows(TRAIN)
    by_family = {}
    for i, r in enumerate(collection):
        by_family.setdefault(r["family"], []).append(i)
    rng = np.random.default_rng(6501)
    fit, held = [], []
    for family, nf, nh in [("trees",320,96),("mazes",160,64)]:
        order = rng.permutation(by_family[family])
        fit.extend(order[:nf])
        held.extend(order[nf:nf+nh])
    remaining = set(range(len(collection))).difference(fit,held)
    rng = np.random.default_rng(6504)
    bins = []
    for labels in [{"trees"},{"mazes"},set(by_family).difference(["trees","mazes"])]:
        bins.append(rng.permutation([i for i in sorted(remaining) if collection[i]["family"] in labels]))
    rl = []
    for u in range(32):
        group = np.concatenate([ids[u*k:(u+1)*k] for ids, k in zip(bins,(8,6,2))])
        rl.extend(rng.permutation(group))
    assert len(set(rl)) == 512 and set(rl).isdisjoint(fit) and set(rl).isdisjoint(held)
    return [[collection[i]["name"] for i in seq] for seq in (fit,held,rl)]


def pre():
    fit, held, _ = pools()
    assert sha(WIT) == "c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9"
    paths = {r["name"]:r["path"] for r in rows(WIT)}
    intake = read(RUN/"MT01/summary.json")
    usable = []
    for split, names in [("train",fit),("held",held)]:
        p = RUN/"MT01"/(split+".jsonl")
        assert sha(p) == intake["hashes"][split]
        tab = rows(p)
        assert [r["name"] for r in tab] == names
        reasons = Counter()
        viable = 0
        for r in tab:
            path = paths[r["name"]]
            expected = []
            for a,b in zip(path,path[1:]):
                expected.append(str(MOVE.index((b[0]-a[0],b[1]-a[1]))))
            es = r["events"]
            ds = [0,.15,.30,.45,.65,.85]
            assert [e["depth"] for e in es] == ds
            assert [e["step"] for e in es] == [min(len(expected)-1,int(f*len(expected))) for f in ds]
            assert r["commands"] == "".join(expected[:es[-1]["step"]])
            reasons.update(e["reason"] for e in es)
            allowed = [e for e in es if e.get("components",0)>1]
            viable += bool(allowed)
            if allowed and split=="train":
                usable.append((r["name"],allowed))
        assert dict(reasons)==intake["counts"][split] and viable==intake["usable_maps"][split]
    updates = rows(RUN/"MT02P/updates.jsonl")+rows(RUN/"MT02T/updates.jsonl")
    rng = np.random.default_rng(6502)
    assert [u["update"] for u in updates] == list(range(1,161))
    for u in updates:
        draw = []
        for _ in range(4):
            name, events = usable[rng.integers(len(usable))]
            draw.append([name, events[rng.integers(len(events))]["step"]])
        assert draw == u["names"] and np.isfinite(u["nll"]).all()
        assert u["peak"] <= .8*1024**3
    assert updates[0]["gradient"]>0 and updates[0]["max_logw_delta"]>0
    phase = RUN/"MT02H"
    summary = read(phase/"summary.json")
    assert sha(phase/"maps.jsonl")==summary["raw"]
    stats = rows(phase/"maps.jsonl")
    assert [r["name"] for r in stats]==held
    nll, acc, per_map = [], [], []
    for r in stats:
        if r["events"]:
            nll.append(np.mean([[e["nll_uniform"],e["nll_learned"]] for e in r["events"]],axis=0))
        correct = []
        for e in r["events"]:
            for p in e["predictions"]:
                probs = np.asarray(p["probabilities"])
                assert np.allclose(probs.sum(1),1) and np.all(probs>=0)
                assert np.array_equal(probs.argmax(1),p["actions"])
                if p["external"]:
                    correct.append(np.asarray(p["actions"])==p["true"])
        if correct:
            acc.extend(correct)
            per_map.append(np.mean(correct,axis=0))
    assert np.allclose(np.mean(nll,axis=0),summary["nll"])
    assert np.array_equal(np.sum(acc,axis=0),summary["correct"])
    assert np.allclose(np.mean(per_map,axis=0),summary["map_accuracy"])
    return dict(train=len(fit),held=len(held),viable=intake["usable_maps"],supervised_updates=len(updates),
                supervised_draws=4*len(updates),frozen_tree_sha256=sha(RUN/"MT02T/model.pt"),
                nll_maps=len(nll),nll=np.mean(nll,axis=0).tolist(),
                external_addresses=len(acc),external_maps=len(per_map),correct=np.sum(acc,axis=0).tolist(),
                accuracy_by_address=np.mean(acc,axis=0).tolist(),accuracy_by_map=np.mean(per_map,axis=0).tolist())


def rl():
    _, _, plan = pools()
    with_controls = []
    updates = []
    for phase in ("MT04P","MT04T"):
        folder=RUN/phase
        summary=read(folder/"summary.json")
        assert sha(folder/"episodes.jsonl")==summary["episodes"] and sha(folder/"model.pt")==summary["weights"]
        for u in rows(folder/"updates.jsonl"):
            assert sha(folder/f"u-{u['update']:02}.pt")==u["weights"]
            updates.append(u)
        with_controls.extend(rows(folder/"episodes.jsonl"))
    assert [u["update"] for u in updates]==list(range(1,33))
    assert [r["sampled"]["name"] for r in with_controls]==plan
    assert len(set(plan))==512
    moves=Counter()
    for i, comp in enumerate(with_controls):
        assert comp["seed"]==int(np.random.SeedSequence([6504,i,1]).generate_state(1)[0])
        assert comp["update"]==1+i//16
        for side in ("sampled","control"):
            r=comp[side]
            assert r["name"]==plan[i] and r["steps"]==len(r["moves"]) and sum(r["geometry"].values())==r["steps"]
            assert r["success"]==(r["status"]=="SUCCESS")
            reward=r["success"]+.1*np.clip((r["d_start"]-r["d_end"])/max(1,r["d_start"]),-1,1)-.001*min(r["steps"],150)
            assert abs(reward-r["reward"])<1e-12
            moves[side]+=r["steps"]
        assert abs(comp["advantage"]-(comp["sampled"]["reward"]-comp["control"]["reward"]))<1e-12
    for j,u in enumerate(updates):
        group=with_controls[j*16:j*16+16]
        assert u["success"]==sum(r["sampled"]["success"] for r in group)
        assert u["decisions"]==sum(r["sampled"]["proposals_disagree"] for r in group)
        assert u["nonzero"]==sum(r["sampled"]["proposals_disagree"]>0 and r["advantage"]!=0 for r in group)
        assert u["peak"]<=.8*1024**3 and u["cpu_cuda_probability_diff"]<=5e-5
    return dict(map_pairs=len(plan),updates=len(updates),physical_commands=dict(moves),
                nonzero_gradient_updates=sum(u["gradient"]>0 for u in updates),
                physical_change_updates=sum(u["changed_prob"]>0 for u in updates),
                final_sha256=sha(RUN/"MT04T/model.pt"),pilot=updates[read(RUN/"MT04P/summary.json")["last"]-1])


if __name__=="__main__":
    phase=sys.argv[1]
    result={"pre":pre,"rl":rl}[phase]()
    result["source_sha256"]=sha(Path(__file__))
    with (HERE/(phase+"-audit.json")).open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
        file.write("\n")
    print(json.dumps(result))
