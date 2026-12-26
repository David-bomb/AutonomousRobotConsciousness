"""Обучение E-0103 по очереди, восстановление из последней завершённой группы."""
import argparse
from collections import Counter
import json
import journal_io
import msvcrt
import time

from protocol import DEV, HERE, LONG, SEED, Schedule, course, digest, read, save
from measure import baseline, event, initialize, measure
from objectives import accepted, advantages, fit
from reserve_objectives import METHODS as RESERVE_METHODS, adapted_advantages
from runtime import encode, tensors
from resume_guard import resume_state
import verify_series
import family_report
import torch


@torch.no_grad()
def collect(learner, row, group):
    rides = [course.CourseRide(row) for _ in range(group)]
    paths = [[] for _ in rides]
    records = [None] * group
    active = list(range(group))
    cache = {}
    while active:
        views = [rides[i].view() for i in active]
        fresh = list(dict.fromkeys(v for v in views if v not in cache))
        if fresh:
            states = [encode(v) for v in fresh]
            logits = learner.net(*tensors(states)) / .25
            logs = logits.log_softmax(1)
            cache.update((v, (s, p)) for v, s, p in zip(fresh, states, logs.unbind()))
        old = torch.stack([cache[v][1] for v in views])
        actions = old.exp().multinomial(1)
        logp = old.gather(1, actions).squeeze(1).tolist()
        keep = []
        for i, v, action, prob in zip(active, views, actions.flatten().tolist(), logp):
            paths[i].append((cache[v][0], action, prob))
            if rides[i].step(action)[1]:
                records[i] = rides[i].record()
            else:
                keep.append(i)
        active = keep
    return paths, records


def save_state(path, learner, scheduler, history, group_count, tape, elapsed):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(net=learner.net.state_dict(), adam=learner.optim.state_dict(), commands=learner.commands,
                    updates=learner.updates, rng=learner.rng.getstate(), cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(), schedule=scheduler, history=history, groups=group_count,
                    tape=tape.stat().st_size, elapsed=elapsed, branch=path.parent.name,
                    peak_bytes=torch.cuda.max_memory_allocated()), temporary)
    temporary.replace(path)


def save_progress(parent,learner,groups,seconds,cfg,*,saved=None):
    path=parent/"progress.json"
    peak=torch.cuda.max_memory_allocated()
    if saved is not None:
        previous=read(path) if path.exists() else {}
        peak=max(peak,previous.get("peak_bytes",0),saved.get("peak_bytes",0))
    info=dict(commands=learner.commands,updates=learner.updates,groups=groups,
              device=str(next(learner.net.parameters()).device),peak_bytes=peak,seconds=round(seconds,2),
              budget=cfg.get("budget",learner.commands))
    if "planned_groups" in cfg:
        info["planned_groups"]=cfg["planned_groups"]
    save(path,info)


def key(cfg):
    name = f"{cfg['method']}-g{cfg['group']}-{cfg['origin']}-s{cfg['seed']}"
    return name if "course" not in cfg else name + "-" + cfg["course"]


def training_temperature(net, temperature):
    if temperature == .25:
        return None
    if temperature <= 0:
        raise ValueError("Sampling temperature must be positive")
    # Both the archived sampler and objective divide forward scores by .25.
    # Scale both forward passes together without changing saved parameters.
    scale = .25 / temperature
    return net.register_forward_hook(lambda module, inputs, scores: scores * scale)


def run(cfg, pools, rows, schedule_type=Schedule):
    parent = HERE / "runs" / key(cfg)
    parent.mkdir(parents=True,exist_ok=True)
    with (parent/"branch.lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as err:
            raise RuntimeError(f"Branch is already being trained: {parent.name}") from err
        try:
            return run_locked(cfg,pools,rows,schedule_type)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


def check_config(parent, cfg):
    """One branch may change its curriculum between budgets, never its optimizer or donor."""
    expected = json.loads(json.dumps(cfg))
    for path in parent.glob("*/config.json"):
        if not path.parent.name.isdecimal():
            continue
        prior = read(path)["config"]
        if path.parent.name == str(cfg.get("budget")):
            equal = prior == expected
        else:
            stable = ("method", "origin", "group", "seed", "course", "temperature",
                      "temperature_after_bump", "learning_rate", "starts_per_batch", "source_weights")
            equal = all(prior.get(k) == expected.get(k) for k in stable)
        if not equal:
            raise ValueError(f"Configuration conflict with {path}. Use a separate branch identifier.")
    return expected


def checked_score(folder, summary):
    """Recount every selection key from both public cohorts before reuse."""
    stage = {row["name"]:row for row in course.bank("stage")}
    ids = {"dev":{row["name"] for row in course.assess_rows("dev")}, "stage":set(stage)}
    if not ids["dev"].isdisjoint(ids["stage"]):
        raise ValueError("Overlapping dev and stage banks")
    verify_series.evaluate(folder, summary, ids, stage)
    rides = read(folder/"dev/rides.json")
    steps = sum(r["steps"] for r in rides)
    if (not steps or any(r["status"] not in {"SUCCESS", "EMPTY", "BROKEN", "LIMIT"}
                         or not 0 <= r["bumps"] <= r["steps"] for r in rides)
            or Counter(r["status"] for r in rides) != summary["dev_status"]
            or sum(r["bumps"] for r in rides) / steps != summary["bumps"]):
        raise ValueError(f"Wrong dev status or collision rate in {folder}")
    return summary


def recover_measurement(folder,summary):
    """Under the branch lock, repair the gap between saving a summary and logging it."""
    journal_io.record(HERE,folder,"measured",summary,recover=True)


def checked_snapshot(folder, summary, expected):
    if (summary.get("config") != expected or read(folder/"config.json")["config"] != expected
            or folder.name != str(expected["budget"]) or summary["commands"] < expected["budget"]):
        raise ValueError(f"Configuration conflict with {folder/'summary.json'}. Use a separate branch identifier.")
    checked_score(folder, summary)
    family_report.audit(folder,summary)
    recover_measurement(folder,summary)
    return summary


def initial_score(origin, seed):
    folder = HERE/"baselines"/f"{origin}-{seed}"
    if (folder/"summary.json").exists():
        return checked_score(folder, read(folder/"summary.json"))
    return baseline(origin, seed)


def group_block(parent, cfg, plan, driver):
    """Group budgets are indexed on disk by their actual command count."""
    plan_config = check_config(parent, cfg)
    cap = cfg["planned_groups"]
    code = digest(driver)
    for child in parent.glob("*/summary.json"):
        if not child.parent.name.isdecimal():
            continue
        summary = read(child)
        if summary["groups"] == cap or summary["config"].get("planned_groups") == cap:
            expected = check_config(parent, dict(cfg, budget=summary["commands"]))
            from review_revision import original_digest
            registration=read(plan)
            if (summary["groups"] != cap or registration["config"] != plan_config
                    or registration.get("budget_unit")!="completed_groups"
                    or registration.get("code") not in (code,original_digest(driver))
                    or read(child.parent/"config.json")["schedule"] != digest(plan)):
                raise ValueError(f"Group budget conflict with {child}")
            return checked_snapshot(child.parent, summary, expected), None
    state = resume_state(parent, cfg)
    course.register(plan, dict(config=cfg, budget_unit="completed_groups", code=code))
    return None, state


def restore_training(learner, data, tape, schedule_type, pools, seed):
    if data is None:
        return schedule_type(pools, seed), {}, 0, 0.
    learner.net.load_state_dict(data["net"])
    learner.optim.load_state_dict(data["adam"])
    learner.commands, learner.updates = data["commands"], data["updates"]
    learner.rng.setstate(data["rng"])
    torch.set_rng_state(data["cpu"])
    torch.cuda.set_rng_state(data["cuda"])
    saved = tuple(data[k] for k in ("schedule", "history", "groups", "elapsed"))
    course.restore_tape(tape, data["tape"])
    return saved


def finish_block(target, outcome):
    checked_score(target, outcome)
    family_report.check_block(target, outcome)
    save(target/"summary.json", outcome)


def run_locked(cfg, pools, rows, schedule_type):
    name = key(cfg)
    parent = HERE / "runs" / name
    target = parent / str(cfg["budget"])
    expected = check_config(parent, cfg)
    result = target / "summary.json"
    if result.exists():
        return checked_snapshot(target, read(result), expected)
    if (HERE/"verified-target.json").exists():
        raise RuntimeError("The dev target has already been verified")
    data = resume_state(parent, cfg)
    seed, origin, method = cfg["seed"], cfg["origin"], cfg["method"]
    initial = initial_score(origin, seed)
    manifest = dict(config=cfg, initial=initial["weights"], registration=digest(HERE/"registration.json"),
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                    method_implementation=digest(HERE/"objectives.py"), inputs=digest(HERE/"train-pools.json"))
    course.register(target / "config.json", manifest)
    learner = initialize(origin, seed)
    checkpoint = parent / "state.pt"
    tape = parent / "groups.jsonl"
    scheduler, history, groups, elapsed = restore_training(learner, data, tape, schedule_type, pools, seed)
    if data is not None and learner.commands>=cfg["budget"]:
        save_progress(parent,learner,groups,elapsed,cfg,saved=data)
    if hasattr(scheduler, "begin_block"):
        scheduler.begin_block(cfg)
    if "temperature_after_bump" in cfg:
        from conditional_exploration import after_bump
        calibration=after_bump(learner.net,cfg.get("temperature",.25),cfg["temperature_after_bump"])
    else:
        calibration=training_temperature(learner.net,cfg.get("temperature",.25))
    event(parent, "train-start", dict(method=method, origin=origin, commands=learner.commands, budget=cfg["budget"]))
    last = learner.commands
    tic = time.monotonic()
    starts_per_batch = cfg.get("starts_per_batch", 1)
    if starts_per_batch != 1 and method != "grpo":
        raise ValueError("The multi-start ablation is registered for GRPO")
    pending_paths, pending_adv = [], []
    with tape.open("ab") as stream:
        while learner.commands < cfg["budget"]:
            task, kind = scheduler.next()
            paths, records = collect(learner, rows[task], cfg["group"])
            rewards = [r["actual_return"] for r in records]
            wins = sum(r["success"] for r in records)
            if hasattr(scheduler, "observe_group"):
                scheduler.observe_group(kind,wins,len(records))
            if wins != len(records):
                scheduler.weak.add(task)
            learner.commands += sum(map(len,paths))
            groups += 1
            allow = accepted(method, records)
            fit_stats = []
            if allow:
                adv = adapted_advantages(method,records) if method in RESERVE_METHODS else advantages(rewards, method, task, history)
                pending_paths.extend(paths)
                pending_adv.extend(adv)
            flush = len(pending_paths) >= starts_per_batch * cfg["group"] or learner.commands >= cfg["budget"]
            if pending_paths and flush:
                objective = "grpo" if method in RESERVE_METHODS else method
                fit_stats = fit(learner, pending_paths, pending_adv, objective)
                pending_paths.clear()
                pending_adv.clear()
            report = dict(group=groups, task=task, kind=kind, wins=wins, varying=min(rewards)!=max(rewards),
                          accepted=allow, commands=learner.commands, updates=learner.updates,
                          mean_loss=sum(s[0] for s in fit_stats)/len(fit_stats) if fit_stats else None,
                          clip_fraction=sum(s[1] for s in fit_stats)/len(fit_stats) if fit_stats else None,
                          max_grad=max((s[2] for s in fit_stats), default=0.),
                          rides=records)
            stream.write((json.dumps(report, separators=(",",":")) + "\n").encode())
            checkpoint_due = learner.commands - last >= 4096 or learner.commands >= cfg["budget"] or groups == 1
            if checkpoint_due and not pending_paths:
                stream.flush()
                save_state(checkpoint, learner, scheduler, history, groups, tape, elapsed+time.monotonic()-tic)
                save_progress(parent,learner,groups,elapsed+time.monotonic()-tic,cfg)
                last = learner.commands
    if calibration:
        calibration.remove()
    weights = target / "weights.pt"
    if not weights.exists():
        course.trainer.freeze(learner.net, weights)
    else:
        saved = torch.load(weights, map_location="cuda", weights_only=True)["state"]
        if not all(torch.equal(value,saved[k]) for k,value in learner.net.state_dict().items()):
            raise ValueError("Frozen weights differ from the resumed checkpoint")
    outcome = measure(learner.net, weights, target)
    outcome.update(config=cfg, commands=learner.commands, updates=learner.updates, groups=groups,
                   elapsed=round(elapsed+time.monotonic()-tic, 2), initial_dev=initial["dev"])
    finish_block(target, outcome)
    event(target, "measured", outcome)
    return outcome


def confirmations(summaries):
    selected = []
    remaining = []
    for origin in ("scratch","grpo","sarsa"):
        ordered = sorted((s for s in summaries if s["config"]["method"] != "grpo" and s["config"]["origin"] == origin),
                         key=lambda r:(-r["dev"],-r["stage"],r["bumps"]))
        selected.append(ordered[0]["config"])
        remaining.extend(ordered[1:])
    if len({c["method"] for c in selected}) == 1:
        others = [s for s in remaining if s["config"]["method"] != selected[0]["method"]]
        selected.append(min(others,key=lambda r:(-r["dev"],-r["stage"],r["bumps"]))["config"])
    result = []
    for seed in (SEED, SEED+1):
        for c in selected:
            for method in (c["method"],"grpo"):
                cfg = dict(c, method=method, budget=LONG, seed=seed)
                if cfg not in result:
                    result.append(cfg)
    return result


def replay_dev(cfg, outcome):
    from policy_impl import Navigator

    folder = HERE / "runs" / key(cfg) / str(cfg["budget"])
    weights = folder/"weights.pt"
    if digest(weights) != outcome["weights"] or digest(DEV) != read(HERE/"data-check.json")["dev"]:
        raise ValueError("Changed weights or dev bank")
    snapshot = torch.load(weights, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        net = Navigator(snapshot["encoder"]).cuda().eval()
    net.load_state_dict(snapshot["state"])
    with torch.inference_mode():
        layout = {r["name"]:course.enriched(r) for r in course.assess_rows("dev")}
        records = read(folder/"dev/rides.json")
        if len(records) != 100 or len(layout) != 100 or {r["name"] for r in records} != layout.keys():
            raise ValueError("Expected one greedy ride on each of the 100 dev maps")
        scores = []
        for record in records:
            ride = course.CourseRide(layout[record["name"]])
            cache = {}
            done = False
            while not done:
                view = ride.view()
                if view not in cache:
                    cache[view] = int(net(*tensors([encode(view)])).argmax(1).item())
                action = cache[view]
                step = ride.env.steps
                if step >= len(record["commands"]) or action != int(record["commands"][step]):
                    raise ValueError(f"Greedy replay mismatch: {record['name']} at {ride.env.steps}")
                _, done = ride.step(action)
            if ride.record() != record:
                raise ValueError(f"Different greedy ride on {record['name']}")
            scores.append(ride.env.status.name == "SUCCESS")
    if sum(scores) != outcome["dev"]:
        raise ValueError("Dev replay score differs from the frozen summary")
    return dict(dev=sum(scores), n=len(scores), cfg=cfg, weights=digest(weights), bank=digest(DEV),
                tape=digest(folder/"dev/rides.json"), commands=sum(r["steps"] for r in records))


def verify_candidate(cfg, outcome):
    verification=replay_dev(cfg,outcome)
    if verification["dev"] < 50 or verification["n"] != 100 or verification["dev"] != outcome["dev"]:
        raise ValueError("Candidate failed independent dev replay")
    save(HERE/"verified-target.json",verification)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", action="store_true")
    args = parser.parse_args()
    if (HERE/"verified-target.json").exists():
        return
    reg = read(HERE/"registration.json")
    assert read(HERE/"objective-check.json")["method_code"] == digest(HERE/"objectives.py")
    assert digest(HERE/"train-pools.json") == reg["train"] and digest(HERE/"queue.json") == reg["queue"]
    assert digest(DEV) == read(HERE/"data-check.json")["dev"]
    pools = read(HERE/"train-pools.json")
    rows = {r["task_id"]:r for pool in pools.values() for r in pool}
    assert all("train" in r["name"] and r["feasible_length"] is not None for r in rows.values())
    short = read(HERE/"queue.json")
    receipts = []
    for cfg in short[:1] if args.first else short:
        receipt = run(cfg, pools, rows)
        receipts.append(receipt)
        if receipt["dev"] >= 50:
            verify_candidate(cfg, receipt)
            return
    if args.first:
        return
    follow = confirmations(receipts)
    course.register(HERE/"confirmation-queue.json",follow)
    for cfg in follow:
        receipt = run(cfg, pools, rows)
        if receipt["dev"] >= 50:
            verify_candidate(cfg, receipt)
            return
    save(HERE/"primary-complete.json", dict(short=len(short), long=len(follow)))


if __name__ == "__main__":
    main()
