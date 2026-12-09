"""Поэтапная SARSA(λ) на штатных открытых полях P1–P3."""
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
E99 = HERE.parent / "E-0099"
sys.path.insert(0, str(E99))
import run as previous
from run import RewardRide, digest, learning, lines, read, save, torch, trainer
from coverage_training import evalsets
from open_field import create_map
from sampling import RetryDeck

BLOCK = 8192
GAMMA = 0.9
TRACE = 0.85
SIZES = {1: (16, 32, 80, 160, 240), 2: (80, 160, 240, 380), 3: (16, 32, 80, 160, 240, 380)}
BASE = E99 / "uniform-80"


class TraceLearner(learning.Learner):
    def learn(self, paths):
        # Forward-view on-policy lambda returns, with a fixed set of Q values per rollout.
        rows = [row for path in paths for row in path]
        predicted = []
        with torch.no_grad():
            for start in range(0, len(rows), self.cfg["batch"]):
                part = rows[start:start+self.cfg["batch"]]
                scores = self.net(*trainer.tensors([r[0] for r in part]))
                actions = torch.tensor([r[1] for r in part], device="cuda")
                predicted.extend(scores.gather(1, actions[:, None]).flatten().tolist())
        offset = 0
        for path in paths:
            assert path[-1][4] and not any(r[4] for r in path[:-1])
            target = 0.0
            for i in reversed(range(len(path))):
                reward = path[i][2]
                if path[i][4]:
                    target = reward
                else:
                    bootstrap = predicted[offset+i+1]
                    target = reward + GAMMA * ((1-TRACE)*bootstrap + TRACE*target)
                path[i][7] = target
            offset += len(path)
        self.rng.shuffle(rows)
        for start in range(0, len(rows), self.cfg["batch"]):
            self.update(rows[start:start+self.cfg["batch"]])

    def loss(self, part, baseline=0., scale=1.):
        scores = self.net(*trainer.tensors([r[0] for r in part]))
        actions = torch.tensor([r[1] for r in part], device="cuda")
        targets = torch.tensor([r[7] for r in part], dtype=torch.float32, device="cuda")
        return torch.nn.functional.smooth_l1_loss(scores.gather(1, actions[:, None]).flatten(), targets)


def banks():
    stages = evalsets()
    stages["fresh100"] = read(E99 / "fresh-val.json")
    bank = lines(previous.E96 / "train.jsonl")
    pools = {t: [r for r in bank if r["tier"] == t] for t in (1, 2, 3)}
    pools[2] = read(E99 / "train.json")[:SIZES[2][-1]]
    occupied = {tuple(r["grid"]) for rows in stages.values() for r in rows}
    for rows in pools.values():
        for r in rows:
            grid = tuple(r["grid"])
            assert grid not in occupied and r["name"].startswith("c96-train")
            occupied.add(grid)
    for t, rows in pools.items():
        rng = random.Random(100100+t)
        shapes = sorted({previous.shape(r) for r in rows})
        assert set(shapes).isdisjoint(previous.shape(r) for group in stages.values() for r in group)
        while len(rows) < SIZES[t][-1]:
            w, h = rng.choice(shapes)
            if rng.randrange(2):
                w, h = h, w
            r = create_map(t, len(rows), "train-e100", rng, w, h)
            if tuple(r["grid"]) not in occupied:
                occupied.add(tuple(r["grid"]))
                rows.append(r)
    assert sum(map(len, pools.values())) == 1000
    previous.checked_save(HERE/"training-bank.json", [r for rows in pools.values() for r in rows])
    return pools, stages


def assess(learner, sets, dest):
    return previous.evaluate(learner.net, sets, dest)


def train_block(learner, pools, sizes, tier, number, weak):
    folder = HERE / f"block-{number:03}"
    current = pools[tier][:sizes[tier]]
    # Equal weight for each older skill, even when their pool sizes differ.
    older = [pools[t][:sizes[t]] for t in range(1, tier)]
    review = [group[i % len(group)] for i in range(max(map(len, older))) for group in older]
    deck = RetryDeck(current, review, 100200+number, False)
    deck.weak.update({name: row for name, row in weak.items() if name in deck.by_name})
    save(folder/"plan.json", dict(tier=tier, sizes=sizes, seed=100200+number, budget=BLOCK,
         initial_weak=deck.weak, commands_before=learner.commands, updates_before=learner.updates))
    learner.net.train()
    used = 0
    covered = set()
    with patch.object(trainer, "OpenRide", RewardRide):
        while used < BLOCK or not set(deck.by_name) <= covered:
            rides = trainer.wave_train(learner, deck, min(1024, BLOCK-used) if used<BLOCK else 1024, previous.NAME)
            covered.update(r["name"] for r in rides)
            used += sum(r["steps"] for r in rides)
            deck.observe(rides, f"block-{number:03}-{used}")
            with (folder/"train.jsonl").open("a", encoding="utf-8") as file:
                for r in rides:
                    file.write(json.dumps(r,separators=(",",":"))+"\n")
    trainer.freeze(learner.net, folder/"weights.pt")
    trainer.snapshot(folder/"state.pt.gz",learner,deck,covered,used,(folder/"train.jsonl").stat().st_size)
    save(folder/"retries.json",deck.retries)
    return folder, deck.weak, used


def main():
    assert torch.cuda.is_available()
    pools, sets = banks()
    stage_sets = {k: sets[k] for k in ("p1","p2","p3")}
    cfg = dict(method="sarsa",lr=.0003,batch=48,epsilon=[.15,.15])
    learner = TraceLearner(cfg)
    trainer.restore(BASE/"state.pt.gz",learner)
    assert next(learner.net.parameters()).is_cuda
    previous.checked_save(HERE/"registration.json",dict(code=digest(Path(__file__)), initial=digest(BASE/"weights.pt"),
        bank=digest(HERE/"training-bank.json"), stage=digest(previous.E96/"stage.jsonl"), gamma=GAMMA,
        trace=TRACE, config=cfg, block=BLOCK, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        criterion="P1 exact 16; P2 and P3 within L+1 on 16 each; all held by one snapshot",
        caps={str(t):list(sizes) for t,sizes in SIZES.items()}))
    if not (HERE/"baseline/summary.json").exists():
        stats = assess(learner,stage_sets,HERE/"baseline")
        assert [stats[k]["qualified"] for k in stage_sets] == [11,13,8]
    sizes = {1:16,2:80,3:16}
    tier, weak, best, stale = 2, {}, {}, {}
    number = 0
    if (HERE/"progress.json").exists():
        state=read(HERE/"progress.json")
        number, tier, weak = state["block"], state["next_tier"], state["weak"]
        sizes,best,stale = [{int(k):v for k,v in state[name].items()} for name in ("sizes","best","stale")]
        trainer.restore(HERE/f"block-{number:03}"/"state.pt.gz",learner)
        if state["stop"]:
            return
    torch.cuda.reset_peak_memory_stats()
    while True:
        number += 1
        folder = HERE/f"block-{number:03}"
        if (folder/"state.pt.gz").exists():
            restored=trainer.restore(folder/"state.pt.gz",learner)
            weak, used=restored["deck"].weak, restored["local"]
        else:
            if (folder/"train.jsonl").exists():
                (folder/"train.jsonl").rename(folder/"interrupted-train.jsonl")
            folder, weak, used = train_block(learner,pools,sizes,tier,number,weak)
        stats = assess(learner, stage_sets, folder/"stage")
        scores = {t:stats[f"p{t}"]["qualified"] for t in (1,2,3)}
        # A fixed, balanced prefix of known training maps diagnoses acquisition vs transfer.
        train_stats = assess(learner,{f"p{t}":pools[t][:min(32,sizes[t])] for t in range(1,tier+1)},folder/"train-check")
        train_q = {t:train_stats[f"p{t}"]["qualified"] for t in range(1,tier+1)}
        before = dict(sizes)
        stop, next_tier = "", tier
        if all(scores[t]==16 for t in range(1,tier+1)):
            if tier == 3:
                stop = "passed"
            else:
                next_tier = 3
                weak = {}
        else:
            for t in range(1,tier+1):
                stale[t] = 0 if scores[t]>best.get(t,-1) else stale.get(t,0)+1
                best[t] = max(scores[t],best.get(t,0))
                if scores[t]<16 and (train_q[t]==min(32,sizes[t]) or stale[t]>=2):
                    options=[n for n in SIZES[t] if n>sizes[t]]
                    if options:
                        sizes[t]=options[0]
                        stale[t]=0
                    elif stale[t]>=3:
                        stop="diagnose"
        result=dict(block=number,tier=tier,trained_sizes=before,stage=scores,train_check=train_q,
                    commands=used,updates=learner.updates,loss=learner.last_loss,peak_bytes=torch.cuda.max_memory_allocated(),
                    weights=digest(folder/"weights.pt"),stop=stop)
        save(folder/"result.json",result)
        print(json.dumps(result),flush=True)
        save(HERE/"progress.json",dict(block=number,next_tier=next_tier,sizes=sizes,best=best,stale=stale,weak=weak,stop=stop))
        if stop:
            break
        tier = next_tier


if __name__ == "__main__":
    main()
