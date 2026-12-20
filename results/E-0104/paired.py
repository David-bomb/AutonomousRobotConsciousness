"""E-0104. Парный GRPO с чистого старта, одинаковые квоты полных групп."""
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "E-0101"
REF = HERE.parent / "E-0102"
DIPLOM = HERE.parents[1]


def allowed_io(event, args):
    if event not in {"open", "os.listdir", "os.scandir", "os.walk", "os.rename", "os.remove"}:
        return
    if not isinstance(args[0], (str, bytes)):
        return
    name = os.path.abspath(os.fsdecode(args[0])).lower().replace("\\", "/")
    if any(key in name for key in ("/maze/datasets", "diverse-100", "validation-100", "/e-0020",
                                   "owner-test-", "/official/", "/validation/", "/e-0102/result.json",
                                   "/e-0102/verification.json")):
        raise PermissionError(name)
    if event == "open" and name.startswith(DIPLOM.as_posix().lower() + "/"):
        if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            if not name.startswith(HERE.as_posix().lower() + "/"):
                raise PermissionError(name)


sys.addaudithook(allowed_io)
sys.path.insert(0, str(REF))
from paired_curriculum import CFG, course, curriculum, source_hashes
from alternatives import PolicyLearner, GROUP, TEMPERATURE, group_wave
from block_restore import initial_weights, resume_block, restore_tape, checked_weights, load_state, apply_state
from common import append, read, lines, digest, save, SEED
from course import register, torch, trainer, CourseDeck, CourseRide
from group_curriculum import BANDS, EXPANSION, next_size, collect_bank, service_example

QUOTAS = (640, 1856, 3904, 7200, 7200, 1984, 4000, 4000, 3968, 4000, 4000, 7200)
ARMS = ("frozen", "adaptive")
REG = HERE / "registration.json"


def event(folder, label, info):
    row = dict(time=datetime.now(timezone.utc).isoformat(), block=folder.relative_to(HERE).as_posix(),
               event=label, **info)
    append(HERE / "events.jsonl", row)
    print(json.dumps(row), flush=True)


def signature(row):
    return row["name"], tuple(row["grid"]), row["fuel"], row["health"]


def pools_for(bank, size, levels, block):
    prefix = bank[:size]
    selected = []
    for row in prefix:
        radius = levels.get(row["name"], 8)
        if radius >= 16 and radius >= row["shortest"]:
            task = row
        else:
            task = course.short_map(row, 101976, radius) or row
        selected.append(task)
    if block == 12:
        return [course.bank("train"), [], selected]
    examples = [v for j, r in enumerate(prefix)
                if (v := service_example(r, ("F", "R")[(j // 10 + j % 10) % 2], 101977))]
    return [selected, prefix, examples]


def decide(pools, tape, levels, step):
    current, prefix, _ = pools
    outcomes = defaultdict(list)
    for row in tape:
        outcomes[row["name"]].append(row["success"])
    changes = []
    for orig, selected in zip(prefix, current, strict=True):
        name = orig["name"]
        before = levels.get(name, 8)
        index = BANDS.index(before)
        draws = outcomes[selected["name"]]
        n, wins = len(draws), sum(draws)
        if n and 4 * wins >= 3 * n:
            index = min(index + 1, len(BANDS) - 1)
        elif n and 4 * wins <= n:
            index = max(0, index - 1)
        levels[name] = BANDS[index]
        changes.append(dict(name=name, task=selected["name"], draws=n, wins=wins,
                            before=before, after=levels[name]))
    return changes, next_size(len(prefix), changes, step, EXPANSION)


def setup():
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError("Run on CUDA with assertions enabled")
    blocks, archived = curriculum()
    orig = read(REF / "registration.json")
    assert archived == orig["archived_blocks"] and CFG == orig["cfg"]
    assert SEED == 95002 and GROUP == 4 and TEMPERATURE == .25
    assert sum(QUOTAS) == 49952 and all(q % 32 == 0 for q in QUOTAS)
    assert course.previous.NAME == "log-linear-exp"
    bank = collect_bank()
    stage, dev = course.bank("stage"), course.assess_rows("dev")
    from audit_splits import shape
    banned = {shape(r["grid"]) for r in stage + dev}
    assert not banned.intersection(shape(r["grid"]) for r in course.bank("train"))
    assert len(stage) == len(dev) == 100
    files = [Path(__file__), OLD / "group_curriculum.py", REF / "registration.json",
             OLD / "grpo-adaptive-distance" / "expansion-clarification.json",
             HERE.parent / "E-0095/data/manifest.json"]
    # Rebuild the historical teaching decisions before using this code with fresh outcomes.
    levels, size = {}, 100
    for i, (_, seed, pools) in enumerate(blocks, 1):
        ref = REF / "scratch" / f"b{i:02}" / "train-result.json"
        files.append(ref)
        assert QUOTAS[i - 1] == read(ref)["episodes"]
        if i < 6:
            continue
        rebuilt = pools_for(bank, size, levels, i)
        for old, new in zip(pools, rebuilt, strict=True):
            assert list(map(signature, old)) == list(map(signature, new))
        if i < 12:
            source = OLD / "grpo-adaptive-distance" / f"b{i-5:03}"
            files.extend([source / "map-decisions.json", source / "train.jsonl"])
            expected = read(source / "map-decisions.json")
            decisions, size = decide(pools, lines(source / "train.jsonl"), levels, i - 5)
            assert decisions == expected
    sources = source_hashes()
    # No historical network supplies any tensor to this run.
    sources.pop("results/E-0100/block-006/weights.pt", None)
    sources.update({p.relative_to(DIPLOM).as_posix(): digest(p) for p in files})
    model = PolicyLearner(CFG)
    assert not model.optim.state and model.updates == model.commands == 0
    assert next(model.net.parameters()).is_cuda
    initial = initial_weights(model.net.state_dict())
    ref_init = torch.load(REF / "scratch/initial.pt", map_location="cpu", weights_only=True)["state"]
    assert initial_weights(ref_init) == initial
    settings = dict(experiment="E-0104", arms=ARMS, from_scratch=True, initial_tensors=initial,
        torch=torch.__version__, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
        method=CFG, seed=SEED, shuffle=SEED+1, group=GROUP, parallel_groups=8, temperature=TEMPERATURE,
        epochs=2, clip=[.8, 1.2], wave_target=1024, wave_first_threshold=course.BUDGET,
        seed_by_block=[s for _, s, _ in blocks], initial_radius=8, radii=BANDS,
        expansion=EXPANSION, shift="at least 75% one up, at most 25% one down, no draws hold",
        short_seed=101976, service_seed=101977, shared=6, reset_weak_before=[1, 6],
        reward=course.previous.NAME, length="shortest physically feasible route, failure=0, cap=.15",
        budget="complete rides per block, groups of four, no coverage extensions",
        rides=QUOTAS, total_per_arm=sum(QUOTAS), stop="after both b12 and paired dev assessment",
        primary="adaptive minus frozen finishes at b12, greedy dev E-0018, one ride per map",
        secondary="greedy E-0095 stage 100 before and after each block, never for sampling or selection",
        sources=sources, plans=archived, checked_historical_decisions=1100)
    register(REG, settings)
    initial_path = HERE / "initial.pt"
    if not initial_path.is_file():
        trainer.freeze(model.net, initial_path)
    checked_weights(initial_path, {"weights": {k:v.detach().cpu() for k,v in model.net.state_dict().items()}})
    return blocks, bank, stage, dev, model


def collect_wave(learner, deck, wanted, groups_left):
    """Reuse the original on-policy sampler and one fit per wave, even at the last pack."""
    pending, rides = [], []
    start = learner.commands
    with patch.object(learner, "learn_groups", pending.extend):
        while learner.commands - start < wanted and len(pending) < groups_left:
            rides.extend(group_wave(learner, deck, 1, CourseRide))
    assert 0 < len(pending) <= groups_left and len(pending) * GROUP == len(rides)
    learner.learn_groups(pending)
    return rides


def metrics(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["grpo_group"]].append(r)
    kinds = Counter()
    for group in groups.values():
        assert sorted(r["grpo_member"] for r in group) == list(range(GROUP))
        assert len({r["name"] for r in group}) == 1
        values = {r["actual_return"] for r in group}
        kinds["all_fail" if values == {0.} else "equal_positive" if len(values) == 1 else
              "mixed" if 0. in values else "different_positive"] += 1
    return dict(count=len(groups), informative=kinds["mixed"] + kinds["different_positive"], **dict(kinds))


def fit_block(model, folder, pools, seed, weak, quota):
    current, prior, extra = pools
    required = {r["name"] for r in current}
    assert len(required) == len(current) and all("train" in r["name"] for r in current+prior+extra)
    snapshot = folder / "state.pt.gz"
    tape = folder / "train.jsonl"
    summary = folder / "summary.json"
    frozen = folder / "weights.pt"
    initial = initial_weights(model.net.state_dict())
    updates, commands = model.updates, model.commands
    if (tape.exists() or snapshot.exists() or summary.exists()) and not (folder / "plan.json").is_file():
        raise ValueError(f"Missing plan for {folder}")
    if summary.exists() and not (snapshot.exists() and frozen.exists() and tape.exists()):
        raise ValueError(f"Incomplete finished block {folder}")
    register(folder / "maps.json", dict(current=current, review=prior, extra=extra))
    register(folder / "plan.json", dict(registration=digest(REG), seed=seed, rides=quota,
        parent=initial, updates=updates, commands=commands, weak=weak, maps=digest(folder / "maps.json")))
    deck = CourseDeck(current, prior, seed, extra)
    deck.weak.update({k:v for k, v in weak.items() if k in required})
    seen, used, offset = set(), 0, 0
    if snapshot.exists():
        state = resume_block(folder, model, current, prior, 0, variants=extra)
        deck, seen, used, offset = (state[k] for k in ("deck", "covered", "local", "records_size"))
        if deck.i * GROUP > quota or deck.i % 8:
            raise ValueError("Invalid group offset")
        if summary.exists():
            if tape.stat().st_size != offset or deck.i * GROUP != quota:
                raise ValueError("Finished tape does not match quota")
            checked_weights(frozen, state)
    restore_tape(tape, offset)
    model.net.train()
    if deck.i * GROUP < quota:
        event(folder, "training", dict(quota=quota, resume=deck.i * GROUP, n=len(current)))
    while deck.i * GROUP < quota:
        wanted = min(1024, course.BUDGET - used) if used < course.BUDGET else 1024
        rides = collect_wave(model, deck, wanted, quota // GROUP - deck.i)
        seen.update(r["name"] for r in rides)
        used += sum(r["steps"] for r in rides)
        assert commands + used == model.commands
        deck.observe(rides, f"{folder.name}/{used}")
        with tape.open("a", encoding="utf-8") as out:
            for r in rides:
                out.write(json.dumps(r, separators=(",", ":")) + "\n")
        trainer.snapshot(snapshot, model, deck, seen, used, tape.stat().st_size, initial=initial)
    if not summary.exists():
        trainer.freeze(model.net, frozen)
    rows = lines(tape)
    stats = course.training_summary(rows)
    assert len(rows) == quota and stats["commands"] == used and deck.i * GROUP == quota
    assert model.updates > updates and initial_weights(model.net.state_dict()) != initial
    assert all(v["exp_avg"].is_cuda and v["exp_avg_sq"].is_cuda for v in model.optim.state.values())
    stats.update(updates=model.updates - updates, groups=metrics(rows), missing=sorted(required - seen),
                 retry=len(deck.retries), extra=deck.used_short, sha256=digest(frozen),
                 state_sha256=digest(snapshot), tape_sha256=digest(tape), mean_return=sum(
                     r["actual_return"] for r in rows) / len(rows))
    register(folder / "retry.json", deck.retries)
    register(summary, stats)
    return dict(deck.weak), rows, stats

def run():
    blocks, bank, stage, dev, model = setup()
    course.evaluate(model.net, stage, HERE / "before", HERE / "initial.pt")
    size, levels, weak = 100, {}, {}
    for i in range(1, 13):
        _, seed, old = blocks[i-1]
        if i == 6:
            weak = {}
        for arm in (("common",) if i <= 6 else ARMS):
            folder = HERE / arm / f"b{i:02}"
            if i > 6:
                parent = HERE / ("common" if i == 7 else arm) / f"b{i-1:02}"
                parent_stats = read(parent / "summary.json")
                assert digest(parent / "state.pt.gz") == parent_stats["state_sha256"]
                state = load_state(parent / "state.pt.gz")
                checked_weights(parent / "weights.pt", state)
                model = PolicyLearner(CFG)
                apply_state(model, state)
                weak = dict(state["deck"].weak)
                register(folder / "fork.json", dict(parent=parent.relative_to(HERE).as_posix(),
                    snapshot=parent_stats["state_sha256"], tensors=initial_weights(model.net.state_dict())))
            pools = pools_for(bank, size, levels, i) if arm == "adaptive" else old
            weak, rows, stats = fit_block(model, folder, pools, seed, weak, QUOTAS[i - 1])
            changes = {}
            if 6 <= i <= 11 and arm != "frozen":
                decisions, size = decide(pools, rows, levels, i - 5)
                changes = dict(advance=sum(r["after"] > r["before"] for r in decisions),
                               retreat=sum(r["after"] < r["before"] for r in decisions), next_size=size)
                register(folder / "map-decisions.json", dict(**changes, decisions=decisions))
            result = course.evaluate(model.net, stage, folder / "stage", folder / "weights.pt")
            event(folder, "completed", dict(stage=result["successes"], qualified=result["qualified"],
                train=stats["successes"], commands=stats["commands"], updates=stats["updates"],
                groups=stats["groups"], missing=len(stats["missing"]), **changes))
    register(HERE / "nomination.json", {arm:digest(HERE / arm / "b12/weights.pt") for arm in ARMS})
    for arm in ARMS:
        path = HERE / arm / "b12/weights.pt"
        model = PolicyLearner(CFG)
        model.net.load_state_dict(torch.load(path, map_location="cuda", weights_only=True)["state"])
        stats = course.evaluate(model.net, dev, HERE / arm / "dev", path)
        event(HERE / arm, "dev", dict(finishes=stats["successes"], n=stats["episodes"]))


if __name__ == "__main__":
    with patch.object(course, "note", event):
        run()
