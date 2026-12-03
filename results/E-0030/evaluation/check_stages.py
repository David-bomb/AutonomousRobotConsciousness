"""Независимая сверка меток U01d и фаз U00–U05 по сохранённым первичным данным."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = HERE.parent / "runs"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))
from maze.grid import destination
from maze.interface import Move


def load(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def compare(a, b):
    require(len(a) == len(b) == 100, "Неполный dev")
    require(all(x["name"] == y["name"] for x, y in zip(a, b, strict=True)), "Иной порядок")
    return dict(changed_moves=sum(x["moves"] != y["moves"] for x, y in zip(a, b)),
                changed_status=sum(x["status"] != y["status"] for x, y in zip(a, b)),
                gains=sum(x["success"] < y["success"] for x, y in zip(a, b)),
                losses=sum(x["success"] > y["success"] for x, y in zip(a, b)))


def check_calibration(held_obs, held_labels, fit_labels, chosen, marginal_record):
    import torch
    sys.path[:0] = [str(HERE.parent), str(RESULTS / "E-0018")]
    from policy_impl import Network, UPPER

    upper = np.asarray(UPPER)
    lower = np.r_[1, upper[:-1] + 1]
    target = np.concatenate(held_labels)
    bins = np.searchsorted(upper, target)
    train_bins = np.searchsorted(upper, np.concatenate(fit_labels))
    frequency = 1 + np.stack([np.bincount(train_bins[:, k], minlength=len(upper)) for k in (0, 1)])
    marginal = frequency / frequency.sum(axis=-1, keepdims=True)
    net = Network().eval()
    net.load_state_dict(torch.load(RUNS / "U01s/frozen.pt", map_location="cpu", weights_only=True))
    np.testing.assert_allclose(marginal, net.marginal.numpy(), atol=1e-7)
    with torch.inference_mode():
        post = net.stock_logits(torch.from_numpy(np.concatenate(held_obs))).softmax(-1).numpy().astype(float)
    for probabilities, record in ((post, chosen), (np.broadcast_to(marginal, post.shape), marginal_record)):
        logloss = -np.log(np.take_along_axis(probabilities, bins[...,None], axis=-1).squeeze(-1)).mean(0)
        np.testing.assert_allclose(record["loss_by_resource"], logloss, atol=1e-5)
        np.testing.assert_allclose(record["logloss"], logloss.mean(), atol=1e-5)
        for cutoff in (10, 25, 50):
            fraction = np.clip((upper-cutoff+1)/(upper-lower+1),0,1)
            predicted = probabilities @ fraction
            observed = target >= cutoff
            np.testing.assert_allclose(record["brier"][str(cutoff)], ((predicted-observed)**2).mean(0), atol=1e-6)


def main():
    train = RESULTS / "E-0020/train-extra/train.jsonl"
    require(digest(train) == "def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea", "SHA T00")
    t00 = {m["name"]: m for m in rows(train)}
    split = load(RUNS / "U01d/split.json")
    held, extra, names = set(split["held"]), set(split["extra"]), split["cases"]
    source = RESULTS / "E-0020/vision/runs/J01t"
    shards = sorted(source.glob("shard-*.json"))
    require(len(shards) == 50 and sha256(b"".join(bytes.fromhex(digest(p)) for p in shards)).hexdigest()
            == split["source"] == "fef6f091899a50a4fc49564afeaf6ce868e0c053d59d4bc41a0a9a0e5fc431a3", "J01t")
    j01 = {x["name"]: x for p in shards for x in load(p)}
    require(len(set(names)) == len(names) == 1200 and len(j01) == 1000 and len(held) == 100
            and len(extra) == 200 and not extra.intersection(j01) and held <= j01.keys()
            and set(names) == extra.union(j01) and set(names) <= t00.keys(), "Разделение геометрий")
    for group, n in [(held, 10), (extra, 20)]:
        require(sorted(Counter(t00[x]["family"] for x in group).values()) == [n]*10, "Квота семейств")
    obs_count = 0
    held_obs, held_labels, fit_labels = [], [], []
    for i, name in enumerate(names):
        case = t00[name]
        log = load(RUNS / f"U01d/case-{i:04d}.json")
        require(log["name"] == name, "Порядок записей")
        if name in j01:
            require(log["moves"] == j01[name]["moves"] and log["status"] == j01[name]["status"], "Журнал учителя")
        grid = case["grid"]
        pos = next((line.index("A"), y) for y, line in enumerate(grid) if "A" in line)
        fuel, health = case["fuel"], case["health"]
        labels = []
        for step, action in enumerate(log["moves"]):
            if step % 3 == 0 and step < 180:
                labels.append((fuel, 2 * health - step % 2))
            to = destination(grid, pos, tuple(Move)[int(action)])
            fuel -= 1
            health -= int(step % 2 == 1)
            if to is not None:
                pos = to
                mark = grid[pos[1]][pos[0]]
                if mark == "F":
                    fuel = 100
                if mark == "R":
                    health = 100
        with np.load(RUNS / f"U01d/case-{i:04d}.npz", allow_pickle=False) as data:
            require(set(data.files) == {"obs", "hours"} and data["obs"].shape == (len(labels), 41)
                    and np.array_equal(data["hours"], labels), "Расхождение меток " + name)
            if name in held:
                held_obs.append(data["obs"])
                held_labels.append(data["hours"])
            else:
                fit_labels.append(data["hours"])
        obs_count += len(labels)
    phases = {}
    u00 = rows(RUNS / "U00/initial.jsonl")
    initial = compare(rows(RESULTS / "E-0020/itinerary/runs/I02/rl-08.jsonl"), u00)
    require(initial["changed_moves"] == initial["changed_status"] == 0, "Контроль U00")
    phases["U00"] = sum(x["success"] for x in u00)
    def best(run):
        data = rows(RUNS / run / "scores.jsonl")
        return max(data, key=lambda x: (x["success"], -x["successful_steps"]))
    u02, u04 = best("U02"), best("U04")
    for key, spec in [("U02", u02), ("U04", u04)]:
        phases[key] = dict(tag=spec["tag"], score=spec["success"])
    u02rows = rows(RUNS / "U02" / (u02["tag"] + ".jsonl"))
    u04rows = rows(RUNS / "U04" / (u04["tag"] + ".jsonl"))
    ablated = rows(RUNS / "U04a/constant.jsonl")
    rl = rows(RUNS / "U03P/train.jsonl") + rows(RUNS / "U03T/train.jsonl")
    require(len(rl) == 240 and not held.intersection(x["name"] for x in rl)
            and all(x["name"] in t00 for x in rl), "Разделение RL")
    require(all(abs(x["reward"]-(x["success"]-.001*min(x["steps"],150))) < 1e-8 for x in rl), "Возвраты RL")
    require(sorted(Counter((x["update"],x["family"]) for x in rl).values()) == [2]*120, "Квоты RL")
    updates = rows(RUNS / "U03P/updates.jsonl") + rows(RUNS / "U03T/updates.jsonl")
    require([x["update"] for x in updates] == list(range(1,13)) and all(x["device"] == "cuda" for x in updates),
            "Фазы обновлений GPU")
    cal = rows(RUNS / "U01s/calibration.jsonl")
    selected = min(cal[1:], key=lambda x: x["logloss"])
    require(digest(RUNS / "U01s/frozen.pt") == digest(RUNS / f"U01s/epoch-{selected['epoch']:02d}.pt"),
            "Снимок U01s")
    check_calibration(held_obs, held_labels, fit_labels, selected, cal[0])
    result = dict(checked_per_resource_labels=2*obs_count, observations=obs_count, maps=len(names),
                  held=len(held), extra=len(extra), fit=len(names)-len(held), rl_episodes=len(rl),
                  rl_distinct_maps=len({x["name"] for x in rl}), train_held_overlap=0,
                  u01_marginal=cal[0], u01_selected=selected, phases=phases, u04a=sum(x["success"] for x in ablated),
                  u00_to_u02=compare(u00,u02rows), u02_to_u04=compare(u02rows,u04rows),
                  u04_to_marginal=compare(u04rows,ablated), u03_first=updates[0],
                  total_panel_argmax_changes=sum(x["flips"] for x in updates),
                  peak_allocated_bytes=max(x["peak"] for x in updates), u05=load(HERE / "U05/result.json"))
    require(result["u05"]["score"] == u04["success"], "Счёт U05 и U04")
    out = HERE / "stages-audit.json"
    if out.exists():
        require(load(out) == result, "Результат сверки изменился")
    else:
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("observations","phases","u04a","u00_to_u02","u02_to_u04",
                                               "u04_to_marginal","u03_first","total_panel_argmax_changes")}))


if __name__ == "__main__":
    main()
