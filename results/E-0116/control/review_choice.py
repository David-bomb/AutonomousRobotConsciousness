"""Choose E-0116 parent from native monitor #2 and #3 of one lane only.

Run with -I -B. The two arguments are SHA-256 of result.json in ordinal order.
All paths are fixed. Reconstruct actual observations, commands and metrics.
This checks greedy choices against logged scores, without model inference.
Only --publish may create the one course decision. No scores in that file.
"""
import argparse
from collections import Counter, deque
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import zlib
from types import SimpleNamespace

P10 = "6066a28d3f3e58e98ad3479d8de614d3c9745b8ab823b1b6eab311654db6340b"
K = "2a3c31ffe79b97f08cfb8afe5a83073a30128b1ed00ab9a5d71242999a343336"
ST = "2947c673d1caf02e94dc3596b7a98095aa3bd1c501f935980d393a50af58dc15"
M = "5c0fea990bfc37584e315cdf654278c153c16ecb3b3f230ad0e397401eea50cd"
H = "13b1579b5907fbf5cbbbfbf5c6e6d33a23a34ed3b071702b16a6fd655ac5ab23"
HERE = Path(__file__).absolute()
ARMS = (("equal54", "d4", 2), ("a54", "direction", 3))
WORDS = ("NORTH", "EAST", "SOUTH", "WEST", "NE", "SE", "SW", "NW")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def checker():
    ref = HERE.with_name("review_block.py")
    need(HERE.name == "review_choice.py" and HERE.parent.name == "control"
         and HERE.parents[1].name == "E-0116", "checker location")
    need(ref.resolve() == ref and all(not (q.is_symlink() or q.is_junction())
         for q in (ref, *ref.parents)) and ref.is_file() and ref.stat().st_nlink == 1, "checker alias")
    data = ref.read_bytes()
    need(hashlib.sha256(data).hexdigest() == K, "block checker")
    ns = dict(__file__=str(ref), __name__="choice_dependency")
    exec(compile(data, str(ref), "exec"), ns)
    b = SimpleNamespace(**ns)
    b.raw(HERE.with_name("review_stage.py"), ST)
    need(b.PIN == P10, "block version")
    return b


B = checker()


def sha(value):
    return B.digest(B.pack(value))


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lane", choices=("alpha", "beta"))
    for name in ("code", "judge", "second", "third"):
        parser.add_argument(name)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args(argv)
    need(args.code == P10 and all(B.is_sha(s) for s in (args.judge, args.second, args.third))
         and args.second != args.third, "invalid pins or duplicate results")
    return args


def lineage(work, spec, proof):
    arm, architecture, _ = spec
    run = work / "runs" / arm
    sig = proof["registration"]
    need(B.is_sha(sig) and B.is_sha(proof["gate"]), "missing anchor")
    reg = B.record(run / "registration.json", sig)
    schedule = B.plan(False, arm)
    B.same({k: reg[k] for k in ("arm","code","architecture","checker","learn","mode","seed","plan")},
           dict(arm=arm, code=P10, architecture=architecture, checker=K, learn=B.L,
                mode="adaptive", seed=96203, plan=schedule), "course registration")
    folder = B.path(work / "gates" / arm)
    need({p.name for p in folder.iterdir()} == {f"{i:04d}.json" for i in range(1,55)},
         "course incomplete or surplus")
    end = B.record(folder / "0054.json", proof["gate"])
    args = SimpleNamespace(lane=work.name, code=P10, arm=arm, index=54,
                           registration=sig, parent=end["parent"], meta=proof["meta"])
    # Verifies COMMIT, metadata and file hashes for every generation. No tensor loading.
    entries, expected = B.receipt_chain(work, run, args)
    B.same({k: end[k] for k in expected}, expected, "final generation")
    for i, (_, meta, report) in enumerate(entries, 1):
        g = B.record(folder / f"{i:04d}.json")
        B.same([g["stage"], report["stage"], g["reviewer_sha"], g["stage_reviewer_sha"],
                g["model"], g["learn"], g["meta"], g["counts"]],
               [schedule[i-1]["stage"]]*2 + [K, ST, meta["parts"]["model"], B.L, sha(meta), meta["counts"]],
               "course witness")
    parent = dict(arm=arm, index=54, registration=sig, gate=sha(end), meta=end["meta"],
                  counts=end["counts"], model=end["model"])
    B.same(proof, dict(**parent, code=P10, checker=K, architecture=architecture), "measured parent")
    return parent, reg["cuda"]


def distances(c, symbol):
    result = dict.fromkeys(c.sites[symbol], 0)
    todo = deque(result)
    while todo:
        here = todo.popleft()
        for there in c.neighbors(here):
            if there is not None and there not in result:
                result[there] = result[here] + 1
                todo.append(there)
    return result


def display(c, task, commands):
    """Emit the hash of each pre-command public view and the first visible services."""
    pos, goal = tuple(task["a"]), tuple(task["b"])
    history = {p: v for p, v in c.kind.items() if v in "FR"}
    to_f, to_r = distances(c, "F"), distances(c, "R")
    last = moved = None
    visible, views = dict(F=0, R=0), []
    for tick, move in enumerate(commands, 1):
        x, y = pos
        window = []
        for j in range(y-1, y+2):
            line = ""
            for i in range(x-1, x+2):
                k = c.kind.get((i, j), "#")
                if k in "AB":
                    k = "."
                if (i, j) == goal:
                    k = "B"
                if k in visible and not visible[k]:
                    visible[k] = tick
                history[i,j] = k
                line += k
            window.append(line)
        memory = ["".join(history.get((i,j), "?") for i in range(c.w)) for j in range(c.h)]
        views.append(sha([memory, window, pos, goal[0]-x, goal[1]-y,
                          to_f.get(pos), to_r.get(pos), last, moved]))
        action = int(move)
        next_pos = c.neighbors(pos)[action]
        moved, last = next_pos is not None, WORDS[action]
        if moved:
            pos = next_pos
    return views, visible


def service_info(c, task):
    if task["direct"] <= min(task["fuel"], task["health"]*2):
        return "optional", ""
    category = "detour" if task["length"] > task["direct"] else "on_path"
    required = ""
    for letter in "FR":
        probe = B.Board(c.card)
        for p in probe.sites[letter]:
            probe.kind[p] = "."
        try:
            probe.native()
        except ValueError as exc:
            if str(exc) != "task not feasible":
                raise
            required += letter
    return category, required


def packets(rows):
    live = list(range(len(rows)))
    tick = 0
    while live:
        for offset in range(0, len(live), 32):
            idx = live[offset:offset+32]
            batch = sha([tick+1, offset, idx])
            for slot, i in enumerate(idx):
                row = rows[i]
                mark, seat, _, scores, command = row["trace"][tick]
                need(mark == batch and B.integer(seat) and seat == slot, "active batch or slot")
                need(isinstance(scores, str) and re.fullmatch("[a-f0-9]{64}", scores), "eight float32")
                logits = struct.unpack("<8f", bytes.fromhex(scores))
                need(all(map(math.isfinite, logits)) and B.integer(command) and
                     command == logits.index(max(logits)) == int(row["ride"]["commands"][tick]),
                     "not first maximum or command mismatch")
        tick += 1
        live = [i for i in live if len(rows[i]["trace"]) > tick]

def verify_rows(rows, targets, lib):
    need(len(rows) == len(targets) == 100 and
         len({r["source"] for r in rows}) == 100, "monitor coverage")
    expected = sorted(targets, key=lambda x: (x["source"], sha(x)))
    B.same(targets, expected, "source order")
    for row, task in zip(rows, targets, strict=True):
        need(set(row) == {"source","task","category","required","seen","trace","ride"},
             "row schema")
        c = lib.board(task["source"])
        y = row["ride"]
        need(set(y) == {"commands","success","status","steps","bumps","repeats","diagonal",
                        "refuels","repairs","services","actual_return"}, "ride schema")
        need(row["source"] == task["source"] and row["task"] == sha(task), "task binding")
        need(B.integer(y["steps"], 1) and y["steps"] == len(row["trace"]) <= c.limit <= 11264,
             "trace length")
        c.physical(task, y)
        views, visible = display(c, task, y["commands"])
        B.same([item[2] for item in row["trace"]], views, "public view")
        B.same(row["seen"], visible, "service visibility")
        B.same([row["category"], row["required"]], service_info(c,task), "service class")
    packets(rows)
    rides = [r["ride"] for r in rows]
    metrics = dict(n=100, status=dict(Counter(r["status"] for r in rides)),
                   wins=sum(r["success"] for r in rides),
                   reward=math.fsum(r["actual_return"] for r in rides),
                   service_wins=sum(bool(r["services"]) and r["success"] for r in rides),
                   classes={}, seen={}, entered={}, served={}, after={})
    for key in ("bumps","steps","repeats"):
        metrics[key] = sum(r[key] for r in rides)
    for symbol, field in (("F","refuels"),("R","repairs")):
        metrics["seen"][symbol] = sum(bool(r["seen"][symbol]) for r in rows)
        metrics["entered"][symbol] = sum(any(event[1] == symbol for event in r["services"]) for r in rides)
        metrics["served"][symbol] = sum(r[field] > 0 for r in rides)
        metrics["after"][symbol] = sum(r[field] > 0 and r["success"] for r in rides)
    for name in ("optional","on_path","detour"):
        cohort = [r["ride"] for r in rows if r["category"] == name]
        metrics["classes"][name] = [sum(r["success"] for r in cohort), len(cohort)]
    return metrics


def rank(metrics, ordinal):
    return (-metrics["wins"], -metrics["reward"], metrics["bumps"], metrics["steps"], ordinal)


def check_measure(spec, parent, targets, measured, lock, scores, tape_sha):
    arm, architecture, ordinal = spec
    proof = dict(**parent, code=P10, checker=K, architecture=architecture)
    B.same(lock, dict(proof=proof, monitor=M, panel="native", exercises=H,
                      ordinal=ordinal, tasks=sha(targets), batch=32, pad="first"), "monitor lock")
    B.same(measured, dict(arm=arm, ordinal=ordinal, panel="native", token=sha(lock), tape=tape_sha,
                          counts=parent["counts"], model=parent["model"], metrics=scores),
           "monitor result")
    return rank(scores, ordinal)


def measure(work, spec, result_sha, targets, lib):
    folder = B.path(work / "measures" / spec[0] / "native")
    need({p.name for p in folder.iterdir()} == {"lock.json","result.json","rides.z"}, "measurement files")
    result = B.record(folder / "result.json", result_sha)
    need(B.is_sha(result["token"]) and B.is_sha(result["tape"]), "measurement anchors")
    lock = B.record(folder / "lock.json", result["token"])
    parent, cuda = lineage(work, spec, lock["proof"])
    data = B.raw(folder / "rides.z", result["tape"])
    parser = zlib.decompressobj()
    raw = parser.decompress(data, 256 * 2**20)
    need(parser.eof and not parser.unused_data and not parser.unconsumed_tail, "monitor compression")
    rows = json.loads(raw)
    need(B.pack(rows) == raw, "monitor JSON")
    scores = verify_rows(rows, targets, lib)
    key = check_measure(spec, parent, targets, result, lock, scores, B.digest(data))
    return key, parent, cuda


def choose(lane, judge, candidates):
    need(lane in ("alpha","beta") and B.is_sha(judge), "reviewer identity")
    need(len(candidates) == 2, "both courses required")
    for (arm, _, ordinal), (key, parent, _) in zip(ARMS, candidates, strict=True):
        need(len(key) == 5 and all(math.isfinite(x) for x in key) and key[-1] == ordinal
             and parent["arm"] == arm, "candidate order")
        need(set(parent) == {"arm","index","registration","gate","meta","counts","model"}
             and parent["index"] == 54 and all(B.is_sha(parent[k]) for k in ("registration","gate","meta","model")),
             "parent schema")
    B.same(candidates[0][2], candidates[1][2], "different CUDA profiles")
    need(candidates[0][1]["model"] != candidates[1][1]["model"], "duplicate model")
    winner = min(candidates, key=lambda x: x[0])[1]
    return dict(lane=lane, arm="choice-a", index=1, code=P10, verdict="pass",
                reviewer_sha=judge, parent=winner)


def review(args):
    B.raw(HERE, args.judge)
    work = B.path(B.ROOT / "exec" / args.lane)
    dest = B.path(work / "gates" / "choice-a" / "0001.json")
    if args.publish:
        need(not os.path.lexists(dest.parent), "selection already attempted")
    B.deployment(work, args.code)
    B.raw(work / "skills" / "panel02.json", H)
    cards = B.record(work / "data" / "monitor" / "rows.json", M)
    lib = B.Library(cards)
    need(len(cards) == len(lib.names) == 100, "monitor roster")
    targets = [lib.board(name).native() for name in sorted(lib.names)]
    ids = (args.second, args.third)
    candidates = [measure(work, spec, h, targets, lib) for spec,h in zip(ARMS, ids, strict=True)]
    receipt = choose(args.lane, args.judge, candidates)
    # Bind again immediately before publication.
    B.raw(HERE, args.judge)
    B.raw(HERE.with_name("review_block.py"), K)
    B.raw(HERE.with_name("review_stage.py"), ST)
    for (arm, _, _), h, (_, parent, _) in zip(ARMS, ids, candidates, strict=True):
        folder = work / "measures" / arm / "native"
        result = B.record(folder / "result.json", h)
        B.raw(folder / "lock.json", result["token"])
        B.raw(folder / "rides.z", result["tape"])
        B.raw(work / "gates" / arm / "0054.json", parent["gate"])
    if args.publish:
        B.publish(dest, B.pack(receipt))
    print(B.pack(dict(published=args.publish, ranks=[a[0] for a in candidates],
                      gate=receipt, sha256=sha(receipt))).decode())

def synthetic():
    from copy import deepcopy
    # Mixed episode lengths, collisions, services, singleton and partial batches.
    tiny = [("AB",1,3,"1"), ("AFB",1,3,"11"), ("AR.B",4,1,"111"), ("AB",1,3,"0")]
    cards = []
    for i in range(100):
        grid, fuel, health, _ = tiny[i % 4]
        if i == 98:
            grid, fuel, health = "AF..B", 1, 4
        cards.append(dict(name=f"s{i:03d}", grid=[grid], fuel=fuel, health=health))
    lib = B.Library(cards)
    targets = [lib.board(name).native() for name in lib.names]
    rows = []
    for i,t in enumerate(targets):
        c = lib.board(t["source"])
        cmds = "1111" if i == 98 else tiny[i%4][3]
        win = cmds[0] == "1"
        required = "F" if i == 98 else ("","F","R","")[i%4]
        events = [[1,required]] if required else []
        view, seen = display(c, t, cmds)
        record = dict(commands=cmds, steps=len(cmds), success=win, status="SUCCESS" if win else "EMPTY",
                      actual_return=float(win), repeats=0, diagonal=0, bumps=int(not win),
                      services=events, refuels=int(required=="F"), repairs=int(required=="R"))
        trace = []
        for j,k in enumerate(cmds):
            values = [0.]*8
            values[int(k)] = values[int(k)+1] = 1.
            trace.append(["", 0, view[j], struct.pack("<8f", *values).hex(), int(k)])
        rows.append(dict(source=t["source"], task=sha(t), required=required,
                         category="on_path" if required else "optional", seen=seen, ride=record, trace=trace))
    for tick in range(4):
        alive = [i for i,row in enumerate(rows) if len(row["trace"]) > tick]
        for offset in range(0,len(alive),32):
            active = alive[offset:offset+32]
            for j,i in enumerate(active):
                rows[i]["trace"][tick][0:2] = [sha([tick+1,offset,active]), j]
    m = verify_rows(rows, targets, lib)
    B.same([m["n"],m["steps"],m["wins"],m["reward"],m["bumps"],m["after"]],
           [100,176,75,75.,25,dict(F=26,R=24)], "synthetic totals")
    diag = 0

    def reject(function, *args):
        nonlocal diag
        try:
            function(*args)
        except (ValueError, KeyError, TypeError, IndexError):
            diag += 1
        else:
            raise RuntimeError("negative accepted")

    for path, replacement in [
        (("source",),"x"), (("task",),"0"*64), (("category",),"optional"), (("required",),""),
        (("seen","F"),0), (("ride","actual_return"),0.), (("ride","services"),[]),
        (("trace",0,0),"b"*64), (("trace",0,1),2), (("trace",0,2),"c"*64),
        (("trace",0,3),"ff"*32), (("trace",0,3),"0"*56), (("trace",0,4),2),
    ]:
        other = deepcopy(rows)
        sub = other[1]
        for loc in path[:-1]:
            sub = sub[loc]
        sub[path[-1]] = replacement
        reject(verify_rows, other, targets, lib)
    reject(verify_rows, rows[:-1], targets, lib)
    reject(verify_rows, rows[::-1], targets, lib)
    change = deepcopy(rows)
    change[0]["trace"][0][4] = 2
    change[0]["ride"]["commands"] = "2"
    reject(packets, change)  # second maximum at a tie, even with matching command
    change = deepcopy(rows)
    change[98]["trace"][-1][1] = 1
    reject(packets, change)

    second, third = ARMS
    count = dict(rides=110592)
    fake, tape = "f"*64, "a"*64
    choices = []
    for name, arch, ordinal in ARMS:
        parent = dict(arm=name, registration=sha(name), gate=sha([name]), meta=sha(["m",name]),
                      index=54, counts=count, model=sha(arch))
        choices.append((rank(m,ordinal), parent, {}))
    root = choices[0][1]
    lock = dict(proof=dict(**root, code=P10, checker=K, architecture="d4"), monitor=M, panel="native",
                exercises=H, ordinal=2, tasks=sha(targets), batch=32, pad="first")
    result = dict(arm="equal54", ordinal=2, panel="native", token=sha(lock), tape=tape,
                  counts=count, model=root["model"], metrics=m)
    need(check_measure(second,root,targets,result,lock,m,tape) == choices[0][0], "synthetic measure")
    reject(check_measure,third,root,targets,result,lock,m,tape)
    for k,v in (("tape",fake),("metrics",dict(m,wins=76)),("token",fake),("ordinal",3)):
        reject(check_measure,second,root,targets,dict(result,**{k:v}),lock,m,tape)
    reject(check_measure,second,root,targets,result,dict(lock,monitor=fake),m,tape)
    for key, value, winner in [(None,0,2),("wins",76,3),("reward",math.nextafter(75.,76.),3),
                               ("bumps",24,3),("steps",175,3),("wins",74,2)]:
        other = dict(m)
        if key:
            other[key] = value
        modified = [choices[0], (rank(other,3), *choices[1][1:])]
        receipt = choose("alpha",fake,modified)
        B.same(receipt,dict(lane="alpha", arm="choice-a", index=1, code=P10,
                            verdict="pass", reviewer_sha=fake, parent=choices[winner-2][1]), "order")
    # A lower-priority feature must not overturn any of these comparisons.
    for modified in (dict(m, wins=76, reward=74.), dict(m, reward=math.nextafter(75.,76.), bumps=30),
                     dict(m, bumps=24, steps=210)):
        other = [choices[0], (rank(modified,3), *choices[1][1:])]
        B.same(choose("beta",fake,other)["parent"], choices[1][1], "ordering priority")
    reject(choose,"alpha",fake,choices[::-1])
    reject(choose,"alpha",fake,choices[:1])
    reject(choose,"alpha",fake,choices+choices)
    reject(choose,"gamma",fake,choices)
    altered = deepcopy(choices)
    altered[1][1]["model"] = altered[0][1]["model"]
    reject(choose,"beta",fake,altered)
    altered = deepcopy(choices)
    altered[0][1]["index"] = 46
    reject(choose,"alpha",fake,altered)
    reject(parse,["alpha",P10,fake,tape,tape])
    reject(parse,["alpha",fake,fake,tape,fake])
    print("SYNTHETIC",len(rows),m["steps"],"rejected",diag,"ranking",9)


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode and __debug__, "use -I -B")
    if sys.argv[1:] == ["--synthetic"]:
        synthetic()
        return
    review(parse(sys.argv[1:]))


if __name__ == "__main__":
    main()
