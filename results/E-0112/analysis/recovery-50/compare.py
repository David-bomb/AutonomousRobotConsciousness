"""T-0003. Сравнение сохранённых поездок. Только стандартная библиотека, вывод в stdout."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean
import zlib

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
PIN = "9aabe642b5eda48742e30f52a9022e073c97f5bb5fb715cc56a8e4161fa9a0e0"
BASE = "results/E-0112"
CHECK = BASE + "/checks"
ARMS = {
    "archive": "results/E-0102/scratch",
    "fixed": "results/E-0105/A/scratch",
    "fresh": BASE + "/early/A",
    **{str(s): f"{CHECK}/dispersion/fcd9cbfbda/roots/{s}/A" for s in (96101, 96102)},
}
CHAIN = ("B12 D25 W28 A26 R34 S37 S38 R39 L38 R40 D43 R43 W44 R44 W45 R45 "
         "T46 R46 A47 R47 S47 R48 W48 N49 RN49 E50 M1").split()
SIDE = "R28 H29 H33 X23 X32 U46".split()
MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1))


def check(ok, where):
    if not ok:
        raise ValueError(where)


def digest(raw):
    return sha256(raw).hexdigest()


def safe(path):
    check(path.is_relative_to(PROJECT) and path.resolve(strict=True) == path, path)
    for p in (path, *path.parents):
        if p == PROJECT.parent:
            break
        check(not (p.is_symlink() or p.is_junction()), p)
    return path


class Inputs:
    def __init__(self):
        raw = safe(HERE / "inputs.json").read_bytes()
        check(digest(raw) == PIN, "inputs.json")
        self.index = json.loads(raw)
        self.used = set()
        check(len({Path(p) for p in self.index}) == len(self.index) == 327, "input count")

    def raw(self, key):
        spec = self.index[key]  # closed list, no discovery in the workspace
        path = safe(PROJECT / key)
        if "prefix_lines_only" in spec:
            n = spec["prefix_lines_only"]
            with path.open("rb") as f:
                data = b"".join(f.readline() for _ in range(n))
            check(len(data.splitlines()) == n, key)
        else:
            data = path.read_bytes()
        check(digest(data) == spec["sha256"], key)
        self.used.add(key)
        return data

    def read(self, key):
        return json.loads(self.raw(key))

    def generation(self, folder, budget):
        contract = self.read(folder + "/contract.json")
        paths = [k for k in self.index if k.startswith(folder + "/gen-") and k.endswith("/COMMIT")]
        check(len(paths) == 1, folder)
        root = paths[0].removesuffix("COMMIT")
        receipt = self.raw(root + "receipt.json")
        check(digest(receipt) == self.raw(paths[0]).decode("ascii").strip(), root)
        record = json.loads(receipt)
        check(record["identity"] == contract and contract["budget"] == budget, folder)
        tape = self.raw(root + "tape.bin")
        check(record["tape"] == digest(tape), folder)
        return contract, record["end"], tape


def by_name(rows):
    indexed = {r["name"]: r for r in rows}
    check(len(indexed) == len(rows), "duplicate ID")
    return indexed


def coordinate(grid, char):
    (point,) = [(x, y) for y, row in enumerate(grid) for x, c in enumerate(row) if c == char]
    return point


def metrics(groups):
    counts = Counter(groups=len(groups))
    for group in groups:
        rows = list(group)
        check(len(rows) == 4 and len({r["name"] for r in rows}) == 1, "group")
        check(all("train" in r["name"] and r["steps"] == len(r["commands"]) for r in rows), "ride")
        n = sum(r["success"] for r in rows)
        counts.update(wins=n, all_failed=int(n == 0), mixed=int(0 < n < 4),
                      varying=int(len({r["actual_return"] for r in rows}) > 1),
                      steps=sum(r["steps"] for r in rows), bumps=sum(r["bumps"] for r in rows))
    return counts


def early(source, arm, base):
    blocks, samples, cards = {}, {}, {}
    archive = arm in ("archive", "fixed")
    pools = None if archive else source.read(base + "/pools.json")
    for j in range(1, 13):
        tag = f"B{j:02}"
        folder = base + "/" + (tag.lower() if archive else tag)
        if archive:
            cfg = source.read(folder + "/plan.json")
            check(cfg["budget"] == 8192 and cfg["method"] == "grpo", folder)
            tape = source.raw(folder + "/train.jsonl")
        else:
            cfg, end, tape = source.generation(folder, 8192)
            check(cfg["branch"] == tag and cfg["width"] == 4 and cfg["seed"] == pools[j-1][0], folder)
        groups = defaultdict(list)
        for line in tape.splitlines():
            r = json.loads(line)
            groups[r["grpo_group"]].append(r)
        first = {}
        for group_id, rides in sorted(groups.items()):
            ordered = sorted(rides, key=lambda x: x["grpo_member"])
            check([r["grpo_member"] for r in ordered] == list(range(4)), (folder, group_id))
            first.setdefault(ordered[0]["name"], ordered)
        m = metrics(groups.values())
        check(set(cfg["current"]) <= first.keys() and m["steps"] >= 8192, folder)
        if not archive:
            check(end["commands"] - cfg["start"]["commands"] == m["steps"], folder)
        blocks[tag] = dict(m, current=len(cfg["current"]))
        if 7 <= j <= 11:
            maps = source.read(folder + "/short-maps.json") if archive else pools[j-1][1][2]
            cards[tag] = {k: {f: r[f] for f in ("grid", "target_service", "fuel", "health", "shortest")}
                          for k, r in by_name(maps).items()}
            check(len(maps) == 177 and all(k.endswith("-local-" + v["target_service"])
                                            for k, v in cards[tag].items()), folder)
            samples[tag] = {k: first[k] for k in cards[tag]}
    return blocks, cards, samples


def same_prefix(card, a, b):
    # Сопоставляем лишь первые 1–3 команды. Любое препятствие исключает пару.
    grid = card["grid"]
    x, y = coordinate(grid, "A")

    def free(i, j):
        return 0 <= j < len(grid) and 0 <= i < len(grid[j]) and grid[j][i] not in "#?"

    for t in range(3):
        if min(a["steps"], b["steps"]) <= t:
            return "ended"
        cmd = a["commands"][t]
        if cmd != b["commands"][t]:
            return "different"
        dx, dy = MOVES[int(cmd)]
        if not free(x+dx, y+dy) or (dx and dy and not (free(x+dx, y) and free(x, y+dy))):
            return "blocked"
        x, y = x+dx, y+dy
        c = grid[y][x]
        if c in "FR":
            if c != card["target_service"]:
                return "other_service"
            field = "refuels" if c == "F" else "repairs"
            check(all(r["services"].startswith(c) and r[field] > 0 for r in (a, b)), "service")
            distance_y = coordinate(grid, "B")[1] - y
            return t + 1, ("above" if distance_y < 0 else "below" if distance_y > 0 else "level")
    return "no_service"


def paired_stats(pairs):
    by_task = defaultdict(list)
    for key, depth, direction, a, b in pairs:
        by_task[key].append((a["success"], b["success"]))
    check(by_task, "empty stratum")
    rates = [mean(mean(r[i] for r in group) for group in by_task.values()) for i in (0, 1)]
    return dict(tasks=len(by_task), pairs=len(pairs), equal_task_pct=[round(x*100, 4) for x in rates],
                wins=[sum(r[i]["success"] for r in pairs) for i in (3, 4)],
                outcomes=Counter(f'{a["success"]}{b["success"]}' for _, _, _, a, b in pairs),
                lost_with_bump=sum(a["success"] and not b["success"] and b["bumps"] > 0
                                   for _, _, _, a, b in pairs))


def compare_local(cards, former, rebuilt, cross):
    keep, skipped = [], Counter()
    for key, card in cards.items():
        match = product if cross else zip
        for a, b in match(former[key], rebuilt[key]):
            result = same_prefix(card, a, b)
            if isinstance(result, str):
                skipped[result] += 1
            else:
                keep.append((key, *result, a, b))
    check(len(keep) + sum(skipped.values()) == 177 * (16 if cross else 4), "matching")
    return dict(all=paired_stats(keep), excluded=skipped,
                by_depth={d: paired_stats([r for r in keep if r[1] == d]) for d in (1, 2, 3)},
                by_goal={x: paired_stats([r for r in keep if r[2] == x])
                         for x in ("above", "level", "below") if any(r[2] == x for r in keep)})


def local_stats(cards, samples):
    rows = [r for g in samples.values() for r in g]
    served = [r for r in rows if cards[r["name"]]["target_service"] in r["services"]]
    check(all(not r["success"] or cards[r["name"]]["target_service"] in r["services"] for r in rows),
          "win without required service")
    return dict(metrics(samples.values()), served=len(served), episodes=len(rows),
                served_failed=Counter(r["status"] for r in served if not r["success"]),
                winning_tasks=sum(any(r["success"] for r in g) for g in samples.values()))


def online(source, meta, threshold):
    old_folder = meta["historical"]["source"].removesuffix("/dev/rides.json")
    new_folder = meta["current"]["source"].removesuffix("/dev.json")
    old_cfg = source.read(old_folder + "/config.json")["config"]
    cfg, end, packed = source.generation(new_folder, threshold)
    for k in ("method", "seed", "course", "budget", "group", "starts_per_batch", "selection_file"):
        check(old_cfg[k] == cfg["config"][k], (k, threshold))
    old = source.raw(old_folder.rsplit("/", 1)[0] + "/groups.jsonl")
    logs = [[json.loads(line) for line in raw.splitlines()] for raw in (old, zlib.decompress(packed))]
    metrics_by_arm = []
    for log in logs:
        steps = 0
        for i, g in enumerate(log, 1):
            check(steps < threshold and g["group"] == i, (threshold, i))
            steps += sum(r["steps"] for r in g["rides"])
            check(g["commands"] == steps and g["wins"] == sum(r["success"] for r in g["rides"]), i)
        check(steps >= threshold and log[-1]["updates"] == 2*len(log), threshold)
        metrics_by_arm.append(dict(metrics([g["rides"] for g in log]), updates=log[-1]["updates"]))
    check([end["commands"], end["updates"], end["groups"]] ==
          [steps, logs[1][-1]["updates"], len(logs[1])], "online receipt")
    same = [g for g in zip(*logs) if g[0]["task"] == g[1]["task"]]
    return dict(threshold=threshold, original_then_new=metrics_by_arm,
                same_task_at_position=[metrics([pair[i]["rides"] for pair in same]) for i in (0, 1)])


def compare_dev(source):
    panel = by_name([json.loads(r) for r in source.raw("results/E-0018/data/dev.jsonl").splitlines()])
    check(len(panel) == 100 and all(k.startswith("e18-dev-") for k in panel), "dev")
    dy = {k: coordinate(r["grid"], "B")[1] - coordinate(r["grid"], "A")[1] for k, r in panel.items()}
    service = CHECK + "/service-paths/625bc6dddd"
    reference = source.read(service + "/M1.json")
    needs = source.read(service + "/needs.json")["cases"]
    check(panel.keys() == needs.keys(), "labels")

    def get_dev(path):
        data = by_name(source.read(path))
        check(data.keys() == panel.keys(), path)
        return data

    def won(data):
        return {k for k, v in data.items() if v["success"]}

    def split(keys):
        return dict(n=len(keys), skill=Counter(needs[k]["skill"] for k in keys),
                    above=sum(dy[k] < 0 for k in keys), below=sum(dy[k] > 0 for k in keys),
                    on_path_required=Counter(needs[k]["required"] for k in keys if needs[k]["skill"] == "on_path"))

    early_dev = {}
    for name, folder in ARMS.items():
        tail = "/dev/rides.json" if name in ("archive", "fixed") else "/B12/dev.json"
        early_dev[name] = get_dev(folder + tail)
    dev = {"B12": [early_dev["archive"], early_dev["fresh"]]}
    groups, classes = {}, {}
    for k in CHAIN[1:] + SIDE:
        info = source.read(f"{CHECK}/historical-pairs/d11995da3b/points/{k}.json")
        saved = info["pair"]
        rows = {r["id"]: r for r in saved["maps"]}
        check(len(saved["maps"]) == len(rows) == 100 and rows.keys() == panel.keys(), k)
        dev[k] = []
        for record, label in (("historical", "former"), ("current", "rebuilt")):
            path = info[record]["source"]
            check(source.index[path]["sha256"] == info[record]["tape"], path)
            rides = get_dev(path)
            for i, r in rides.items():
                check(all(r[f] == rows[i][label][f] for f in
                          ("commands", "steps", "bumps", "status", "success", "services",
                           "refuels", "repairs", "actual_return")), (k, i))
            dev[k].append(rides)
        left, right = map(won, dev[k])
        check(set(saved["gained"]) == right-left and set(saved["lost"]) == left-right, k)
        if k in ("D25", "R34"):
            groups[k] = online(source, info, 131072 if k == "D25" else 65536)
        if k in ("A26", "R34", "R39", "M1"):
            name = f"{service}/points/{k}.json"
            check(source.index[name]["sha256"] == reference["records"][k]["data"], name)
            cases = source.read(name)["cases"]
            classes[k] = []
            for side, label in enumerate(("former", "rebuilt")):
                views = cases[label]["views"]
                check(views.keys() == panel.keys(), name)
                for i, t in views.items():
                    r = dev[k][side][i]
                    required = set(needs[i]["required"])
                    visits = set(r["services"])
                    category = ("success" if r["success"] else "optional_failure" if not required else
                                "D" if required <= visits else "C" if visits else
                                "B" if required & set(t["seen"]) else "A")
                    check(category == t["category"] and visits == set(t["visit"]) and
                          r["status"] == t["result"] and t["required"] == needs[i]["required"], (k, i))
                classes[k].append(views)

    wins = {k: list(map(won, pair)) for k, pair in dev.items()}
    lost = wins["M1"][0] - wins["M1"][1]
    on_path = {i for i in lost if needs[i]["skill"] == "on_path"}
    view = classes["M1"][1]
    check(all(view[i]["category"] in "ABCD" for i in on_path), "on_path")
    by_class = {}
    for c in "ABCD":
        cases = {i for i in on_path if view[i]["category"] == c}
        by_class[c] = dict(n=len(cases), first_differs=sum(
            dev["M1"][0][i]["commands"][0] != dev["M1"][1][i]["commands"][0] for i in cases))

    def delta(start, end, side):
        old, new = wins[start][side], wins[end][side]
        first = {i for i in panel if dev[start][side][i]["commands"][0] != dev[end][side][i]["commands"][0]}
        return dict(gained=split(new-old), lost=split(old-new), gained_first=len(first & (new-old)),
                    lost_first=len(first & (old-new)), changed_first=len(first),
                    identical=sum(dev[start][side][i]["commands"] == dev[end][side][i]["commands"] for i in panel))

    edges = list(zip(CHAIN, CHAIN[1:])) + [("R39", "M1"), ("R40", "M1"), ("R34", "R39")]
    return dict(panel=split(panel), early={k: split(won(v)) for k, v in early_dev.items()},
                stages={k: dict(archive=split(a), fresh=split(b), common=len(a & b),
                                new=split(b-a), lost=split(a-b)) for k, (a, b) in wins.items()},
                changes={a+"-"+b: [delta(a, b, s) for s in (0, 1)] for a, b in edges},
                on_path_lost=by_class, lost_status=Counter(dev["M1"][1][i]["status"] for i in lost),
                lost_with_bump=sum(dev["M1"][1][i]["bumps"] > 0 for i in lost),
                lost_ever_won_in_new_chain=split(lost & set.union(*(wins[k][1] for k in CHAIN))),
                lost_ever_won_with_sides=split(lost & set.union(*(v[1] for v in wins.values()))),
                online=groups)


def main():
    source = Inputs()
    results = {"inputs_sha256": PIN, "source_sha256": digest(Path(__file__).read_bytes()),
               "scope": "Saved train and E-0018 dev only. Paired numbers: archive then comparison. "
                        "A/B counts once. All-to-all pairs share rides and are dependent."}
    results["dev"] = compare_dev(source)
    early_stats = {}
    for arm, base in ARMS.items():
        blocks, cards, samples = early(source, arm, base)
        if arm == "archive":
            original, reference = samples, cards
        check(cards == reference and all(x == cards["B07"] for x in cards.values()), arm)
        entry = dict(blocks=blocks, local={k: local_stats(cards[k], v) for k, v in samples.items()})
        if arm != "archive":
            for label, cross in (("member", False), ("all_pairs", True)):
                entry[label] = {k: compare_local(cards[k], original[k], v, cross) for k, v in samples.items()}
        early_stats[arm] = entry
    results["training"] = early_stats
    dose = source.read(CHECK + "/dose/d89945dd27/all/verified.json")
    results["train_banks"] = dose["treatments"]
    results["bank_controls"] = {k: dict(scores=r["scores"], end=r["end"]) for k, r in dose["points"].items()}
    top = source.read("results/E-0103/service-followup/dev-50-through-221.json")
    results["archive_50"] = {k: top[k] for k in ("first", "last", "score", "snapshots", "by_phase")}
    check(source.index.keys() == source.used, source.index.keys() - source.used)
    print(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
