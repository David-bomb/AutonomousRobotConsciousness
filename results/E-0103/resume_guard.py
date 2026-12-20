"""Проверять ветку без записи до инициализации модели, регистрации и обрезки ленты."""
import json

import torch
from protocol import digest, read
from family_report import training_rows
from tape_checks import check_group


def counters(row):
    keys = ("groups", "commands", "updates")
    if any(type(row.get(k)) is not int or row[k] < 0 for k in keys):
        raise ValueError("Invalid checkpoint counters")
    return tuple(row[k] for k in keys)


def resume_state(parent, cfg):
    checkpoint = parent/"state.pt"
    tape = parent/"groups.jsonl"
    progress = parent/"progress.json"
    frozen = sorted((p for p in parent.glob("*/summary.json") if p.parent.name.isdecimal()),
                    key=lambda p: int(p.parent.name))
    if not checkpoint.exists():
        if (frozen or progress.exists() or (tape.exists() and tape.stat().st_size)
                or any(parent.glob("*/weights.pt"))):
            raise ValueError(f"Missing state.pt in {parent}. Restore the checkpoint or use a new branch.")
        return None

    state = torch.load(checkpoint, weights_only=False, map_location="cpu")
    if state.get("branch", parent.name) != parent.name:
        raise ValueError("Checkpoint belongs to another branch")
    if not {"net","adam","rng","cpu","cuda","schedule","history","elapsed"} <= state.keys():
        raise ValueError("Incomplete state.pt. Restore the checkpoint or use a new branch.")
    groups, commands, updates = counters(state)
    if (not groups or not tape.is_file() or type(state.get("tape")) is not int
            or not 0 < state["tape"] <= tape.stat().st_size):
        raise ValueError("Invalid checkpoint offset in the training tape")
    if "planned_groups" in cfg:
        if groups > cfg["planned_groups"] or groups % cfg["starts_per_batch"]:
            raise ValueError("Checkpoint is beyond the requested group budget or between updates")
    elif frozen and int(frozen[-1].parent.name) > cfg["budget"]:
        raise ValueError("Earlier budget has no frozen receipt")

    # A checkpoint can be newer than progress.json (atomic writes, in that order).
    # It can never be older than a published snapshot or a recorded progress point.
    points = [counters(state)]
    if progress.exists():
        p = read(progress)
        points.append(counters(p))
        if "planned_groups" not in cfg and p["budget"] > cfg["budget"]:
            raise ValueError("Requested budget precedes the active training block")
    limits = {}
    for path in frozen:
        summary = read(path)
        point = counters(summary)
        budget = int(path.parent.name)
        config = summary["config"]
        if (config["budget"] != budget or point[1] < budget
                or config.get("planned_groups", point[0]) != point[0]
                or read(path.parent/"config.json")["config"] != config):
            raise ValueError(f"Invalid frozen budget in {path}")
        points.append(point)
        limits[point[0]] = min(limits.get(point[0], budget), budget)
    if any(g > groups or c > commands or u > updates for g, c, u in points):
        raise ValueError("Checkpoint predates a recorded budget or progress point")

    # Check the credited prefix only. A crashed collector may leave a partial next line.
    if "branch" not in state and (not frozen or counters(summary)!=(groups,commands,updates)):
        raise ValueError("Legacy checkpoint lacks a matching frozen snapshot")
    rows = training_rows(cfg)
    expected = set(points)
    count = last_update = 0
    with tape.open("rb") as stream:
        for i in range(1, groups + 1):
            line = stream.readline()
            if not line.endswith(b"\n") or stream.tell() > state["tape"]:
                raise ValueError("Incomplete group in checkpoint tape")
            entry = json.loads(line)
            if entry.get("task") not in rows:
                raise ValueError(f"Unknown training task at group {i}")
            check_group(entry,rows[entry["task"]],cfg,i,last_update)
            rides = entry["rides"]
            if ((i in limits and count >= limits[i])
                    or (i == groups and "budget" in cfg and count >= cfg["budget"])):
                raise ValueError("Training already passed a budget in an earlier group")
            count += sum(ride["steps"] for ride in rides)
            if (entry["group"] != i or len(rides) != cfg["group"] or entry["commands"] != count
                    or entry["updates"] < last_update
                    or any(len(ride["commands"]) != ride["steps"] for ride in rides)):
                raise ValueError(f"Inconsistent training tape at group {i}")
            last_update = entry["updates"]
            expected.discard((i, count, last_update))
        if stream.tell() != state["tape"] or expected:
            raise ValueError("Checkpoint, progress or frozen counters disagree with the tape")

    if frozen:
        weights = frozen[-1].parent/"weights.pt"
        if digest(weights) != summary["weights"]:
            raise ValueError("Last frozen weights changed")
        if summary["groups"] == groups:
            saved = torch.load(weights, map_location="cpu", weights_only=True)["state"]
            if saved.keys() != state["net"].keys() or any(
                    not torch.equal(v, state["net"][k]) for k, v in saved.items()):
                raise ValueError("Checkpoint differs from the last frozen weights")
    return state
