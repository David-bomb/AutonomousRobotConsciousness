"""Independent E-0114 block verification. CPU only. No imports from the experiment.

Run from the lab with isolated Python (-I -B). Without --publish this never
writes. With --publish the sole permanent output is the next immutable gate.
This verifies stored training evidence, not policy predictions or physics.
"""
import argparse
from collections import Counter, deque
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import sys
import uuid
import zlib

ROOT = Path(__file__).absolute().parents[1]
PARTS = {"model", "adam", "global", "queue", "counts", "shuffle", "actions"}
COUNTS = ("waves", "groups", "rides", "steps", "updates")
FILES = {"state.pt", "groups.z", "report.json"}
STAGES = (
    ("touch", 6, .0016, .70, [1], 0, 0, 0, 0, 0),
    ("turn", 8, .0012, .80, [1, 2, 2, 3, 3, 4], 0, 0, 0, 0, 0),
    ("near", 8, .0008, .85, [2, 3, 4, 5, 6, 8], 8, 0, 0, 1, 3),
    ("exit", 8, .0005, .95, [3, 5, 7, 9, 12], 16, 0, 2, 3, 5),
    ("long", 8, .00035, .90, [6, 8, 12, 16, 24], 12, 6, 2, 4, 8),
    ("native", 8, .00020, .85, [8, 16, 24, 32], 6, 18, 4, 5, 12),
    ("retain", 8, .00010, .80, [12, 16, 24, 32], 4, 20, 4, 6, 16),
)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def is_sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def pack(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode()


def same(x, y, label):
    require(pack(x) == pack(y), label)


def integer(x, minimum=0):
    return type(x) is int and x >= minimum


def path(p):
    require(p.is_relative_to(ROOT) and p.resolve() == p and ".." not in p.parts, "path")
    require(not any(a.is_symlink() or a.is_junction() for a in (p, *p.parents)), "alias")
    return p


def raw(p, expected=None):
    f = path(p)
    require(f.is_file() and f.stat().st_nlink == 1, "non-regular input")
    data = f.read_bytes()
    if expected is not None:
        require(digest(data) == expected, "file SHA " + f.name)
    return data


def record(p, expected=None):
    data = raw(p, expected)
    obj = json.loads(data)
    same_bytes = pack(obj)
    require(same_bytes == data, "noncanonical JSON " + p.name)
    return obj


def plan(pilot):
    rows = []
    for stage, (name, n, rate, temp, radii, service, native, retry, lead, leave) in enumerate(STAGES, 1):
        for i in range(n):
            rows.append(dict(stage=stage, name=name, rate=rate, temp=temp, radii=radii,
                             service=service, native=native, retry=retry, lead=lead, leave=leave,
                             waves=1 if pilot else 8, last=i == n-1))
    return rows[:2] if pilot else rows


def seed(source, purpose, index=0):
    msg = f"96203|{source}|{purpose}|{index}".encode("ascii")
    return int(digest(msg)[:16], 16)


def logical(x):
    """Length-prefixed logical encoding, independent of file packing or device."""
    import torch
    h = hashlib.sha256()

    def feed(data):
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)

    def visit(value):
        if isinstance(value, torch.Tensor):
            require(value.device.type == "cpu", "review must stay on CPU")
            feed(pack(["tensor", str(value.dtype), list(value.shape)]))
            feed(value.detach().contiguous().numpy().tobytes())
        elif isinstance(value, dict):
            feed(pack(["dict", len(value)]))
            for k in sorted(value, key=lambda a: (str(type(a)), a)):
                visit(k)
                visit(value[k])
        elif isinstance(value, (tuple, list)):
            feed(pack([type(value).__name__, len(value)]))
            for item in value:
                visit(item)
        elif type(value) is float:
            require(math.isfinite(value), "nonfinite state")
            feed(b"f" + struct.pack(">d", value))
        else:
            feed(pack([type(value).__name__, value]))
    visit(x)
    return h.hexdigest()


def receipt_chain(work, run, args):
    found = {}
    for folder in path(run / "attempts").iterdir():
        require(path(folder).is_dir() and re.fullmatch("[0-9a-f]{32}", folder.name), "attempt")
        seal = path(folder / "COMMIT")
        if not os.path.lexists(seal):
            continue
        only = {p.name for p in folder.iterdir()}
        require(only == FILES | {"meta.json", "COMMIT"}, "unexpected sealed files")
        rec = record(seal)
        require(set(rec) == {"index", "meta"} and integer(rec["index"], 1)
                and is_sha(rec["meta"]) and rec["index"] not in found, "fork or bad seal")
        found[rec["index"]] = (folder, rec["meta"])
    require(set(found) == set(range(1, args.index + 1)), "gap, rollback or surplus")
    parent = args.registration
    previous_gate = None
    counts = dict.fromkeys(COUNTS, 0)
    entries = []
    for i in range(1, args.index + 1):
        folder, meta = found[i]
        m = record(folder / "meta.json", meta)
        require(integer(m["index"], 1) and m["index"] == i and m["registration"] == args.registration
                and m["parent"] == parent and set(m["files"]) == FILES and set(m["parts"]) == PARTS
                and all(is_sha(v) for v in m["parts"].values()), "receipt linkage")
        c = m["counts"]
        require(set(c) == set(COUNTS) and all(integer(c[k], counts[k]) for k in COUNTS), "counter rewind")
        nw = i * (1 if args.lane == "pilot" else 8)
        require((c["waves"], c["groups"], c["rides"]) == (nw, nw*32, nw*256)
                and c["steps"] >= c["rides"], "budget")
        for name, sha in m["files"].items():
            require(is_sha(sha), "file pin")
            raw(folder / name, sha)
        report = record(folder / "report.json", m["files"]["report.json"])
        same(report["counts"], c, "report counters")
        same(report["index"], i, "report generation")
        gate = dict(lane=args.lane, arm=args.arm, code=args.code, registration=args.registration,
                    index=i, parent=parent, meta=meta, counts=c, verdict="pass", prior_gate=previous_gate)
        if i < args.index:
            old = raw(work / "gates" / args.arm / f"{i:04d}.json")
            verdict = json.loads(old)
            require(old == pack(verdict) and verdict["reviewer_sha"] == digest(raw(ROOT / "control/review_block.py")), "prior gate integrity")
            same({k: verdict[k] for k in gate}, gate, "prior verdict")
            previous_gate = digest(old)
        else:
            require(args.parent == parent and args.meta == meta, "external anchor")
        parent, counts = meta, c
        entries.append((folder, m, report))
    return entries, gate


def load_state(entry):
    import torch
    folder, m, _ = entry
    data = raw(folder / "state.pt", m["files"]["state.pt"])
    state = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    require(set(state) == PARTS, "state keys")
    same({k: logical(v) for k, v in state.items()}, m["parts"], "logical state")
    same(state["counts"], m["counts"], "state counters")
    return state


def read_waves(entry):
    folder, m, _ = entry
    data = raw(folder / "groups.z", m["files"]["groups.z"])
    parser = zlib.decompressobj()
    buf = parser.decompress(data)
    require(parser.eof and not parser.unused_data and not parser.unconsumed_tail, "compressed tape")
    rows = json.loads(buf)
    require(pack(rows) == buf, "noncanonical tape")
    return rows


def check_task(t):
    require(set(t) == {"source", "mode", "a", "b", "fuel", "health", "length", "direct", "station"},
            "task fields")
    require(integer(t["length"], 1) and integer(t["direct"], 1) and t["length"] >= t["direct"]
            and all(integer(t[k], 1) and t[k] <= 100 for k in ("fuel", "health")), "task bounds")
    require(t["a"] != t["b"] and all(isinstance(p, list) and len(p) == 2
            and all(integer(v) and v < 64 for v in p) for p in (t["a"], t["b"])), "coordinates")


def ride_check(task, row):
    t = row["steps"]
    require(integer(t, 1) and t <= 32768 and len(row["commands"]) == t
            and re.fullmatch("[0-7]+", row["commands"]), "commands")
    require(row["status"] in {"SUCCESS", "BROKEN", "EMPTY", "LIMIT"}
            and row["success"] is (row["status"] == "SUCCESS"), "terminal status")
    for k in ("bumps", "repeats", "refuels", "repairs", "diagonal"):
        require(integer(row[k]) and row[k] <= t, "ride count " + k)
    require(row["diagonal"] == sum(c >= "4" for c in row["commands"])
            and row["repeats"] + row["bumps"] <= t, "movement counts")
    events = row["services"]
    require(len(events) <= t - row["bumps"], "service count")
    clock = 0
    f, hp = task["fuel"], task["health"]
    totals = Counter()
    for pos, k in events:
        require(integer(pos, clock + 1) and pos <= t and k in ("F", "R"), "service events")
        require(pos-clock <= f and (pos-1)//2 - clock//2 < hp, "service after failure")
        f -= pos-clock
        hp -= pos//2 - clock//2
        if k == "F":
            f = 100
        else:
            hp = 100
        totals[k] += 1
        clock = pos
        require(f > 0 and hp > 0 or clock == t, "nonterminal exhaustion")
    require((totals["F"], totals["R"]) == (row["refuels"], row["repairs"]), "service counts")
    require(t - clock <= f and (t-1)//2 - clock//2 < hp, "step past failure")
    f -= t-clock
    hp -= t//2 - clock//2
    expected = 0.
    if row["success"]:
        n = task["length"]
        require(t - row["bumps"] >= task["direct"] and t >= n and clock < t, "premature finish")
        x = (t-n) / max(2, n/2)
        scale = .15/(math.log(2) + 1 + math.expm1(3)/2)
        cost = (scale*math.log1p(x) if x <= 1 else
                scale*(math.log(2)+(x-1)/2) if x <= 3 else
                scale*(math.log(2)+1+math.expm1(x-3)/2) if x < 6 else .15)
        expected = 1.-cost
    else:
        status = "EMPTY" if f == 0 else "BROKEN" if hp == 0 else "LIMIT"
        require(status == row["status"], "resource outcome")
    same(row["actual_return"], expected, "reward")


def summary(rows):
    import numpy as np
    keys = ("steps", "success", "refuels", "repairs", "repeats", "diagonal", "bumps")
    counts = {k: sum(row[k] for row in rows) for k in keys}
    returns = [row["actual_return"] for row in rows]
    q = [0, .25, .5, .75, .9, 1]
    return dict(n=len(rows), status=dict(Counter(row["status"] for row in rows)), **counts,
                ret=math.fsum(returns), rewards=np.quantile(returns, q).tolist(),
                lengths=np.quantile([r["steps"] for r in rows], q).tolist(),
                winning_returns=sorted({round(x, 3) for x in returns if x > 0}),
                service_rides=sum(bool(r["services"]) for r in rows),
                service_wins=sum(bool(r["services"]) and r["success"] for r in rows))


class Draws:
    """Rebuild the order of every card and repeat without using the task generator."""
    def __init__(self, names, mode, old):
        self.names = names
        self.mode = mode
        self.order = random.Random(seed("course", "decks"))
        self.pools = {"original": [], "short": [], "service": []}
        self.retry, self.history = deque(maxlen=128), deque(maxlen=128)
        self.draws = self.request = self.stage = 0
        if old is not None:
            self.order.setstate(old["order"])
            self.pools = {k: list(v) for k, v in old["pools"].items()}
            self.draws, self.request, self.stage = old["draws"], old["request"], old["stage"]
            self.retry.extend(old["retry"])
            self.history.extend(old["history"])

    def draw(self, which):
        deck = self.pools[which]
        if not deck:
            strata = [self.names[k::10] for k in range(10)]
            for group in strata:
                self.order.shuffle(group)
            for j in range(90):
                strata_order = list(range(10))
                self.order.shuffle(strata_order)
                deck.extend(strata[k][j] for k in strata_order)
            deck.reverse()
        return deck.pop()

    def wave(self, groups, cfg):
        if self.stage != cfg["stage"]:
            self.stage = cfg["stage"]
            self.history.clear()
        order = ["original"]*cfg["native"] + ["service"]*cfg["service"] + ["retry"]*cfg["retry"]
        order.extend(["short"]*(32-len(order)))
        self.order.shuffle(order)
        for g, k in zip(groups, order, strict=True):
            issued, task = g["issued"], g["task"]
            check_task(task)
            require(integer(issued["ordinal"]) and issued["ordinal"] == self.draws
                    and issued["request"] == k, "ordinal or kind")
            source, repeat = None, None
            if k == "original":
                source = self.draw(k)
                require(task["mode"] == "native", "wrong native task")
            if k == "service":
                typ = "FR"[self.request % 2]
                require(issued["kind"] == typ and issued["angle"] == self.request//2 % 8
                        and 1 <= issued["lead"] <= cfg["lead"] and 2 <= issued["leave"] <= cfg["leave"]
                        and integer(issued["trials"], 1) and issued["trials"] <= 12, "service request")
                self.request += 1
                for _ in range(issued["trials"]):
                    source = self.draw(k)
                if "radius" in issued:
                    require(issued["trials"] == 12, "early service fallback")
                    source = None
                else:
                    require(task["mode"] == typ and task["station"] is not None, "service label")
            if k == "retry":
                if self.mode == "fixed" and self.history:
                    repeat = self.history[seed("course", "repeat", self.draws) % len(self.history)]
                if self.mode == "adaptive" and self.retry:
                    repeat = self.retry.popleft()
                if repeat is not None:
                    same(task, repeat, "repeated task")
                    source = repeat["source"]
            require(issued.get("repeated", False) is (repeat is not None), "repeat label")
            if source is None:
                source = self.draw("short")
                require(issued["radius"] in cfg["radii"] and integer(issued["slack"]) and
                        issued["slack"] <= (0 if cfg["name"] == "touch" else min(6, 1+issued["radius"]//3))
                        and task["mode"] in ("near", "native"), "short label")
            require(source == task["source"], "card order")
            if self.mode == "fixed" and k != "retry":
                self.history.append(task)
            self.draws += 1
        if self.mode == "adaptive":
            for g in groups:
                if g["issued"]["request"] == "retry":
                    continue
                good = sum(r["success"] and r["steps"] <= g["task"]["length"]+1 for r in g["rides"])
                if good < 4:
                    self.retry.append(g["task"])

    def verify(self, q):
        random.Random(0).setstate(q["sampler"])
        expected = dict(mode=self.mode, stage=self.stage, order=self.order.getstate(),
                        pools=self.pools, retry=list(self.retry), history=list(self.history),
                        request=self.request, draws=self.draws, sampler=q["sampler"])
        same(q, expected, "queue and deck state")


def check_wave(w, shuffle, comparison, np):
    rows = []
    transitions = used = informative = 0
    noise = []
    for group in w["groups"]:
        ordinal = group["issued"]["ordinal"]
        rides = group["rides"]
        require(len(rides) == 8, "incomplete group")
        for j, row in enumerate(rides):
            ride_check(group["task"], row)
            rng = np.random.Generator(np.random.PCG64(seed(comparison, "action", f"{ordinal}.{j}")))
            rng.gumbel(size=(row["steps"], 8))
            noise.append(rng.bit_generator.state)
        rows.extend(rides)
        size = sum(r["steps"] for r in rides)
        transitions += size
        if len({r["actual_return"] for r in rides}) > 1:
            informative += 1
            used += size
    require(digest(pack(noise)) == w["noise"], "noise streams")
    stats = w["stats"]
    updates = 2*((used+255)//256)
    for k, v in dict(transitions=transitions, used=used, informative=informative, updates=updates).items():
        same(stats[k], v, "GRPO count " + k)
    require(integer(stats["nonzero"]) and stats["nonzero"] <= updates and 0 <= stats["clipped"] <= 1
            and stats["max_grad"] >= 0 and math.isfinite(stats["loss"]), "training diagnostics")
    if used:
        require(0 <= stats["initial_logp_error"] < .0002 and is_sha(stats["first_grad"])
                and integer(stats["checked"], 1) and stats["checked"] <= transitions, "policy consistency")
        permutation = list(range(used))
        for _ in range(2):
            shuffle.shuffle(permutation)
    else:
        require(stats["loss"] == stats["max_grad"] == stats["clipped"] == 0, "inactive GRPO")
    return rows, updates


def check_state(state, prior_parts, cfg, nonzero, torch):
    n = state["counts"]["updates"]
    net, opt = state["model"], state["adam"]
    require(net and all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in net.values()),
            "model dtype or finite")
    if nonzero:
        require(logical(net) != prior_parts["model"], "no model change")
    groups = opt["param_groups"]
    require(len(groups) == 1 and groups[0]["lr"] == cfg["rate"] and groups[0]["betas"] == (.9, .999)
            and groups[0]["weight_decay"] == 0 and groups[0]["eps"] == 1e-8
            and not any(groups[0].get(k) for k in ("amsgrad", "maximize", "fused", "foreach")),
            "optimizer schedule")
    ids = groups[0]["params"]
    require(ids == list(range(len(ids))) and len(ids) == len(net), "optimizer order")
    require(set(opt["state"]) == (set(ids) if n else set()), "Adam coverage")
    for k, param in zip(ids, net.values(), strict=True):
        if not n:
            break
        adam = opt["state"][k]
        require(set(adam) == {"step", "exp_avg", "exp_avg_sq"}
                and adam["step"].numel() == 1 and adam["step"].item() == n, "Adam clock")
        for name in ("exp_avg", "exp_avg_sq"):
            value = adam[name]
            require(value.shape == param.shape and value.dtype == param.dtype
                    and torch.isfinite(value).all().item(), "Adam tensors")
        require((adam["exp_avg_sq"] >= 0).all().item(), "negative second moment")
    require(logical(state["global"]) == prior_parts["global"], "unexpected global RNG use")
    random.Random(0).setstate(state["global"]["python"])
    for k in ("torch", "cuda"):
        rng = state["global"][k]
        require(rng.dtype == torch.uint8 and rng.ndim == 1 and rng.numel() > 0, "RNG tensor")


def verify(args):
    import numpy as np
    import torch

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" and not torch.cuda.is_initialized(), "GPU access")
    torch.set_num_threads(1)
    work = path(ROOT / "exec" / args.lane)
    run = path(work / "runs" / args.arm)
    pilot = args.lane == "pilot"
    comparison = "pilot" if pilot else "course"
    reg = json.loads(raw(run / "registration.json", args.registration))
    require(reg["arm"] == args.arm and reg["code"] == args.code and reg["seed"] == 96203
            and reg["mode"] in ("adaptive", "fixed") and reg["architecture"] in ("d4", "old"),
            "registration")
    require(set(reg["initial"]) == PARTS and all(is_sha(v) for v in reg["initial"].values()),
            "initial fingerprints")
    require(args.arm in (("continuous", "restart") if pilot else ("a54", "new54", "old54"))
            and reg["mode"] == ("fixed" if args.arm in ("new54", "old54") else "adaptive")
            and reg["architecture"] == ("old" if args.arm == "old54" else "d4"), "wrong course")
    require(reg["checker"] == digest(raw(ROOT / "control/review_block.py")), "checker pin")
    profile = reg["cuda"]
    require(profile["deterministic"] is True and profile["tf32"] is False
            and profile["threads"] == [1, 1] and profile["device"] == 0, "registered device")
    schedule = plan(pilot)
    same(reg["plan"], schedule, "registered course")
    require(1 <= args.index <= len(schedule), "block number")
    cfg = schedule[args.index-1]
    require(reg["learn"] == "28aef39c080e39114651844303446747316276613b9d6775bba3a21426a66354",
            "learn pin")
    cards = json.loads(raw(work / "data/learn/rows.json", reg["learn"]))
    names = [row["name"] for row in cards]
    families = [row["family"] for row in cards]
    del cards
    require(len(names) == len(set(names)) == 900 and len(set(families)) == 10
            and families == families[:10]*90, "learn roster")
    entries, gate = receipt_chain(work, run, args)
    _, meta, report = entries[-1]
    state = load_state(entries[-1])
    waves = read_waves(entries[-1])
    require(len(waves) == cfg["waves"] and report["stage"] == cfg["stage"], "block schedule")
    before = dict.fromkeys(COUNTS, 0)
    prev_parts = reg["initial"]
    previous_queue = None
    shuffle = random.Random(seed(comparison, "permute"))
    if len(entries) > 1:
        prior = load_state(entries[-2])
        previous_queue = prior["queue"]
        before = prior["counts"].copy()
        prev_parts = entries[-2][1]["parts"]
        shuffle.setstate(prior["shuffle"])
    else:
        initial_queue = dict(order=random.Random(seed("course", "decks")).getstate(),
                             sampler=random.Random(seed("course", "tasks")).getstate(),
                             pools=dict(short=[], service=[], original=[]), retry=[], history=[],
                             stage=0, mode=reg["mode"], request=0, draws=0)
        initial = dict(counts=before, shuffle=shuffle.getstate(), queue=initial_queue,
                       actions=dict(next=0, comparison=comparison, algorithm="PCG64.Gumbel"))
        for k, v in initial.items():
            require(logical(v) == prev_parts[k], "initial " + k)
    draws = Draws(names, reg["mode"], previous_queue)
    rows = []
    nonzero = informed = 0
    for w in waves:
        draws.wave(w["groups"], cfg)
        batch, updates = check_wave(w, shuffle, comparison, np)
        rows.extend(batch)
        before["waves"] += 1
        before["groups"] += len(w["groups"])
        before["rides"] += len(batch)
        before["steps"] += sum(row["steps"] for row in batch)
        before["updates"] += updates
        nonzero += w["stats"]["nonzero"]
        informed += w["stats"]["informative"]
    same(meta["counts"], before, "cumulative budget")
    require(report["signals"] == informed and report["gradients"] == nonzero, "update summary")
    require(not pilot or nonzero > 0, "pilot signal")
    stats = summary(rows)
    same(report["summary"], stats, "block summary")
    same(state["actions"], dict(next=before["groups"], comparison=comparison,
                               algorithm="PCG64.Gumbel"), "action cursor")
    require(shuffle.getstate() == state["shuffle"], "permutation RNG")
    draws.verify(state["queue"])
    check_state(state, prev_parts, cfg, nonzero, torch)
    require(sum(t.numel() for t in state["model"].values()) ==
            (93152 if reg["architecture"] == "old" else 31421), "model size")
    require(not torch.cuda.is_initialized(), "unexpected CUDA context")
    gate.update(reviewer_sha=digest(raw(ROOT / "control/review_block.py")),
                learn=reg["learn"], stage=cfg["stage"], model=meta["parts"]["model"],
                noise=digest(pack([w["noise"] for w in waves])),
                measured=dict(wins=stats["success"], reward=stats["ret"], steps=stats["steps"],
                              informative=informed, nonzero=nonzero))
    return gate, work / "gates" / args.arm / f"{args.index:04d}.json"


def publish(dest, data):
    require(os.name == "nt" and not os.path.lexists(path(dest)), "gate exists or wrong OS")
    path(dest.parent).mkdir(exist_ok=True, parents=True)
    pending = path(dest.with_name(uuid.uuid4().hex + ".part"))
    with pending.open("xb") as f:
        require(f.write(data) == len(data), "short write")
        f.flush()
        os.fsync(f.fileno())
    require(raw(pending) == data, "gate staging")
    pending.rename(dest)  # No replacement on Windows.
    require(raw(dest) == data, "gate readback")


def main():
    require(sys.flags.isolated and sys.dont_write_bytecode and __debug__, "use -I -B")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lane", choices=("pilot", "alpha", "beta"))
    ap.add_argument("arm")
    ap.add_argument("index", type=int)
    for name in ("code", "registration", "parent", "meta"):
        ap.add_argument(name)
    ap.add_argument("--publish", action="store_true")
    args = ap.parse_args()
    require(re.fullmatch("[a-z0-9_-]{1,46}", args.arm) and args.index >= 1, "identity")
    require(all(is_sha(v) for v in (args.code, args.registration, args.parent, args.meta)), "pins")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    gate, dest = verify(args)
    data = pack(gate)
    if args.publish:
        publish(dest, data)
    print(pack(dict(published=args.publish, gate=gate, sha256=digest(data))).decode())


if __name__ == "__main__":
    main()
