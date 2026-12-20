"""Поэтапная SARSA(λ) на штатных открытых полях P1–P3."""
import json
import random
import sys
from uuid import uuid4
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
import block_restore as checkpoints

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


def block_plan(pools, sizes, tier, number, weak, commands, updates):
    current = pools[tier][:sizes[tier]]
    # Equal weight for each older skill, even when their pool sizes differ.
    older = [pools[t][:sizes[t]] for t in range(1, tier)]
    review = [group[i % len(group)] for i in range(max(map(len, older))) for group in older]
    deck = RetryDeck(current, review, 100200+number, False)
    deck.weak.update({name: row for name, row in weak.items() if name in deck.by_name})
    return deck,dict(tier=tier,sizes=sizes,seed=100200+number,budget=BLOCK,
                     initial_weak=dict(deck.weak),commands_before=commands,updates_before=updates)


def train_block(learner, pools, sizes, tier, number, weak):
    folder = HERE / f"block-{number:03}"
    deck,plan=block_plan(pools,sizes,tier,number,weak,learner.commands,learner.updates)
    if (folder/"plan.json").exists():
        checkpoints.checked_summary(folder/"plan.json",plan)
    else:
        save(folder/"plan.json",plan)
    initial=checkpoints.initial_weights(learner.net.state_dict())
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
    trainer.snapshot(folder/"state.pt.gz",learner,deck,covered,used,(folder/"train.jsonl").stat().st_size,initial=initial)
    save(folder/"retries.json",deck.retries)
    return folder, deck.weak, used


def archive_interruption(folder):
    track=folder/"train.jsonl"
    if track.exists():
        track.rename(folder/f"interrupted-train-{uuid4().hex}.jsonl")


def initial_state():
    pins=read(previous.E96/"legacy-blocks.json")["blocks"]["E-0099/uniform-80"]
    if (digest(BASE/"state.pt.gz")!=pins["state"] or digest(BASE/"registered.json")!=pins["registration"]
            or digest(BASE/"weights.pt")!=read(BASE/"train-result.json")["weights_sha256"]):
        raise ValueError("E-0100 initial state differs from the registered E-0099 donor")
    state=checkpoints.load_state(BASE/"state.pt.gz")
    check_weights(BASE,state)
    return state


def check_weights(folder,state):
    snapshot=torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)
    frozen=snapshot["state"]
    if (snapshot["encoder"]!="cnn" or frozen.keys()!=state["weights"].keys()
            or any(not torch.equal(v,state["weights"][k]) for k,v in frozen.items())):
        raise ValueError(f"Saved weights differ from the training state at {folder}")


def checked_block(folder,deck,plan,*,initial=None):
    if not (folder/"plan.json").is_file():
        raise ValueError(f"Missing block plan at {folder}")
    checkpoints.checked_summary(folder/"plan.json",plan)
    track=folder/"train.jsonl"
    state=checkpoints.load_state(folder/"state.pt.gz")
    saved=state["deck"]
    if (not isinstance(saved,RetryDeck) or saved.current!=deck.current or saved.prior!=deck.prior
            or saved.by_name!=deck.by_name or not saved.weak.keys()<=deck.by_name.keys()
            or state["commands"]!=plan["commands_before"]+state["local"]
            or state["local"]<plan["budget"] or state["updates"]<=plan["updates_before"]
            or not deck.by_name.keys()<=set(state["covered"])):
        raise ValueError(f"Training state, coverage or budget mismatch at {folder}")
    episodes,_=checkpoints.check_tape(track,state,{r["name"] for r in deck.current+deck.prior},initial=initial)
    if episodes!=saved.i or track.stat().st_size!=state["records_size"]:
        raise ValueError(f"Unexpected training tape at {folder}")
    if (folder/"retries.json").is_file() or (folder/"result.json").exists():
        checkpoints.checked_summary(folder/"retries.json",saved.retries)
    check_weights(folder,state)
    return state


def checked_assessment(path,sets):
    groups={}
    for key,rows in sets.items():
        samples=read(path/f"{key}.json")
        if len(samples)!=len(rows):
            raise ValueError(f"Missing assessment rides at {path}")
        for row,sample in zip(sorted(rows,key=lambda v:v["name"]),samples,strict=True):
            expected=checkpoints.replay_record(RewardRide(row,previous.NAME),sample["commands"])
            if sample!=dict(expected,changes=[],location=row.get("location")):
                raise ValueError(f"Different ride at {path} on {row['name']}")
        groups[key]=dict(previous.probe.counts(samples),
                         mean_return=sum(r["actual_return"] for r in samples)/len(samples))
    return checkpoints.checked_summary(path/"summary.json",groups)


def continue_series(learner,pools,stage_sets,initial):
    pointer=HERE/"progress.json"
    recorded=read(pointer) if pointer.exists() else None
    if recorded is not None and (type(recorded["block"]) is not int or recorded["block"]<1):
        raise ValueError("Not a valid E-0100 progress marker")
    state=initial
    sizes={1:16,2:80,3:16}
    tier,weak,best,stale=2,{}, {}, {}
    number=0
    while True:
        number+=1
        folder=HERE/f"block-{number:03}"
        report=folder/"result.json"
        completed=report.is_file()
        if recorded is not None and number<=recorded["block"] and not completed:
            raise ValueError(f"Missing completed block at {folder}")
        deck,plan=block_plan(pools,sizes,tier,number,weak,state["commands"],state["updates"])
        start=checkpoints.initial_weights(state["weights"])
        if (folder/"state.pt.gz").exists():
            state=checked_block(folder,deck,plan,initial=start)
            if not completed:
                if not (folder/"retries.json").exists():
                    save(folder/"retries.json",state["deck"].retries)
                checkpoints.apply_state(learner,state)
        else:
            if completed or any((folder/n).exists() for n in ("retries.json","stage","train-check")):
                raise ValueError(f"Missing state at {folder}")
            if (folder/"plan.json").exists():
                checkpoints.checked_summary(folder/"plan.json",plan)
            archive_interruption(folder)
            checkpoints.apply_state(learner,state)
            train_block(learner,pools,sizes,tier,number,weak)
            state=checked_block(folder,deck,plan,initial=start)
        weak,used=state["deck"].weak,state["local"]
        def scores_for(name,sets):
            path=folder/name
            if completed or (path/"summary.json").exists():
                return checked_assessment(path,sets)
            return assess(learner,sets,path)
        stats=scores_for("stage",stage_sets)
        scores={t:stats[f"p{t}"]["qualified"] for t in (1,2,3)}
        train_stats=scores_for("train-check",{f"p{t}":pools[t][:min(32,sizes[t])] for t in range(1,tier+1)})
        train_q={t:train_stats[f"p{t}"]["qualified"] for t in range(1,tier+1)}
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
        peak=read(report)["peak_bytes"] if completed else torch.cuda.max_memory_allocated()
        result=dict(block=number,tier=tier,trained_sizes=before,stage=scores,train_check=train_q,
                    commands=used,updates=state["updates"],loss=state["loss"],peak_bytes=peak,
                    weights=digest(folder/"weights.pt"),stop=stop)
        progress=dict(block=number,next_tier=next_tier,sizes=sizes,best=best,stale=stale,weak=weak,stop=stop)
        if completed:
            checkpoints.checked_summary(report,result)
        else:
            save(report,result)
            print(json.dumps(result),flush=True)
        if recorded is None or number>recorded["block"]:
            save(pointer,progress)
        elif number==recorded["block"]:
            checkpoints.checked_summary(pointer,progress)
        if stop:
            if recorded and recorded["block"]>number:
                raise ValueError("E-0100 progress exceeds the stopping block")
            return progress
        tier=next_tier


def main():
    assert torch.cuda.is_available()
    pools, sets = banks()
    stage_sets = {k: sets[k] for k in ("p1","p2","p3")}
    cfg = dict(method="sarsa",lr=.0003,batch=48,epsilon=[.15,.15])
    learner = TraceLearner(cfg)
    initial=initial_state()
    assert next(learner.net.parameters()).is_cuda
    registration=HERE/"registration.json"
    source=digest(Path(__file__))
    if registration.exists():
        revision=read(HERE/"resume-revision.json")
        if digest(registration)!=revision["registration"] or source!=revision["after"]:
            raise ValueError("Unknown E-0100 registration or code revision")
        source=revision["before"]
    previous.checked_save(registration,dict(code=source, initial=digest(BASE/"weights.pt"),
        bank=digest(HERE/"training-bank.json"), stage=digest(previous.E96/"stage.jsonl"), gamma=GAMMA,
        trace=TRACE, config=cfg, block=BLOCK, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        criterion="P1 exact 16; P2 and P3 within L+1 on 16 each; all held by one snapshot",
        caps={str(t):list(sizes) for t,sizes in SIZES.items()}))
    if (HERE/"baseline/summary.json").exists():
        stats=checked_assessment(HERE/"baseline",stage_sets)
    else:
        checkpoints.apply_state(learner,initial)
        stats=assess(learner,stage_sets,HERE/"baseline")
    if [stats[k]["qualified"] for k in stage_sets] != [11,13,8]:
        raise ValueError("Wrong initial stage performance")
    torch.cuda.reset_peak_memory_stats()
    continue_series(learner,pools,stage_sets,initial)


if __name__ == "__main__":
    main()
