"""Independent E-0116 block verification. CPU only. No imports from the experiment.

Run from the lab with isolated Python (-I -B). Without --publish this never
writes. With --publish the sole permanent output is the next immutable gate.
Verify the frozen program, generated tasks, recorded motion, first-stage labels,
draws, losses, counters and logical states. No CUDA inference or optimizer replay.
"""
import argparse
from collections import Counter, deque
import hashlib
from functools import lru_cache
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
PIN = "6066a28d3f3e58e98ad3479d8de614d3c9745b8ab823b1b6eab311654db6340b"
STUDY = "a4436334ce34615e090e55676a72c114e4d8c3bd26192d6045d50e2b79182865"
L = "28aef39c080e39114651844303446747316276613b9d6775bba3a21426a66354"
COURSES = {"sample14":14, "equal54":54, "a54":54, "plain22":22}
PILOTS = ("continuous","restart")
MOVES = ((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
PARTS = {"model", "adam", "global", "queue", "counts", "shuffle", "actions"}
COUNTS = ("waves", "groups", "rides", "steps", "updates")
FILES = {"state.pt", "groups.z", "report.json"}
STAGES = (
    ("touch", 6, .0016, .80, [1], 0, 0, 0, 0, 0),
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


def plan(pilot, arm):
    rows = []
    for stage, (name, n, rate, temp, radii, service, native, retry, lead, leave) in enumerate(STAGES, 1):
        for i in range(n):
            rows.append(dict(stage=stage, name=name, rate=rate, temp=temp, radii=radii,
                             service=service, native=native, retry=retry, lead=lead, leave=leave,
                             waves=1 if pilot else 8, last=i == n-1))
    require(arm in (PILOTS if pilot else COURSES), "lane and arm")
    return [rows[0], rows[6]] if pilot else rows[:COURSES[arm]]


def deployment(work, code):
    require(code == PIN and ROOT.name == "E-0116", "revision")
    tree = path(work / "code/r010")
    manifest = json.loads(raw(tree / "pin.json", PIN))
    files = manifest["files"]
    require(manifest["rev"] == "r010" and len(files) == 33, "manifest")
    actual = {f.relative_to(tree).as_posix() for f in tree.rglob("*") if path(f).is_file()}
    require(actual == set(files) | {"pin.json"}, "deployed files")
    for n, d in files.items():
        raw(tree / n, d)
    recipe = json.loads(raw(tree / "recipe.json", files["recipe.json"]))
    require(recipe["study"] == "E-0116" and recipe["plan"] == STUDY and
            recipe["root_seed"] == 96203, "study")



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


def receipt_chain(work, run, args, *, full=None):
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
    require(set(found) == set(range(1, (full or args.index) + 1)), "gap, rollback or surplus")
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
            if args.lane != "pilot":
                require(verdict["stage_reviewer_sha"] == digest(raw(ROOT / "control/review_stage.py")), "stage reviewer pin")
            require(verdict["model"] == m["parts"]["model"] and verdict["learn"] == L, "prior model")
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
    buf = parser.decompress(data, 256 * 2**20)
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
    require(integer(t, 1) and t <= 13824 and len(row["commands"]) == t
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


class Board:
    """One learn geometry. Preserve Move order only where it determines a draw."""
    def __init__(self, card):
        self.card = card
        self.name = card["name"]
        rows = card["grid"]
        self.w, self.h = len(rows[0]), len(rows)
        self.limit = self.w*self.h*8
        self.kind = {(x,y): c for y,line in enumerate(rows) for x,c in enumerate(line) if c != "#"}
        self.open = tuple(p for p,c in self.kind.items() if c in ".AB")
        self.sites = {symbol: [p for p,c in self.kind.items() if c == symbol] for symbol in "ABFR"}
        require(self.limit <= 13824 and len(self.sites["A"]) == len(self.sites["B"]) == 1, "learn card")
        self.edges = {}

    def neighbors(self, p):
        if p not in self.edges:
            x,y = p
            targets = []
            for u,v in MOVES:
                q = x+u,y+v
                ok = q in self.kind and (not (u and v) or
                                         ((x+u,y) in self.kind and (x,y+v) in self.kind))
                targets.append(q if ok else None)
            self.edges[p] = tuple(targets)
        return self.edges[p]

    def distance(self, origin, depth=None, axes=False, stop=None):
        d, q = {origin:0}, deque([origin])
        while q:
            p = q.popleft()
            if depth is not None and d[p] == depth:
                break
            choices = self.neighbors(p)
            for x in choices[:4] if axes else choices:
                if x is None or x in d:
                    continue
                d[x] = d[p]+1
                if x == stop:
                    return d
                q.append(x)
        return d

    def shortest(self, a, b, fuel, health, s):
        """Independent distance only. Earlier arrivals with no less of either stock dominate."""
        if s <= min(fuel,2*health):
            return s
        remain = self.distance(b)
        frontier = {(a, fuel, health)}
        best = self.limit+1
        visited = {}
        for step in range(self.limit):
            if not frontier or step >= best:
                break
            nxt = set()
            for p,f,h in frontier:
                lower = remain[p]
                if step+lower >= best:
                    continue
                if lower <= min(f,h*2-step%2):
                    best = step+lower
                    continue
                stocks = visited.setdefault((p,step%2), [])
                if any(a0 >= f and b0 >= h for a0,b0 in stocks):
                    continue
                stocks[:] = [(a0,b0) for a0,b0 in stocks if a0 > f or b0 > h]
                stocks.append((f,h))
                for to in self.neighbors(p):
                    tile = self.kind.get(to)
                    pos = p if to is None else to
                    if pos == b:
                        best = min(best,step+1)
                        continue
                    nf = 100 if tile == "F" else f-1
                    nh = 100 if tile == "R" else h-step%2
                    if nf > 0 and nh > 0 and step+1+remain[pos] < best:
                        nxt.add((pos,nf,nh))
            frontier = nxt
        require(best <= self.limit, "task not feasible")
        return best

    def task(self, mode, a, b, fuel, health, station=None, direct=None):
        require(a != b and self.kind[a] in ".AB" and self.kind[b] in ".AB", "ordinary endpoints")
        if direct is None:
            direct = self.distance(a,stop=b)[b]
        length = self.shortest(a,b,fuel,health,direct)
        return dict(source=self.name,mode=mode,a=a,b=b,fuel=fuel,health=health,
                    length=length,direct=direct,station=station)

    def native(self):
        return self.task("native",self.sites["A"][0],self.sites["B"][0],
                         self.card["fuel"],self.card["health"])

    def ordinary(self, rng, r, slack):
        for _ in range(12):
            b = rng.choice(self.open)
            outer = [(p,n) for p,n in self.distance(b,r).items() if n and self.kind[p] in ".AB"]
            if outer:
                d = outer[-1][1]
                a = rng.choice([p for p,n in outer if n == d])
                return self.task("near",a,b,d+slack,(d+slack+1)//2,direct=d)
        return self.native()

    def station(self, rng, kind, a_len, b_len, angle):
        if not self.sites[kind]:
            return
        site = rng.choice(self.sites[kind])
        d = self.distance(site, max(a_len,b_len))
        aa = [p for p,n in d.items() if n == a_len and self.kind[p] in ".AB"]
        bb = [p for p,n in d.items() if n == b_len and self.kind[p] in ".AB"]
        if not aa or not bb:
            return
        rng.shuffle(bb)
        bb.sort(key=lambda p: round(math.atan2(p[1]-site[1],p[0]-site[0])*4/math.pi)%8 != angle)
        rng.shuffle(aa)
        total = a_len+b_len
        hp = (a_len+1)//2 if kind == "R" else (total+4)//2
        fuel = a_len if kind == "F" else total+3
        for a in aa[:3]:
            lengths = self.distance(a,total)
            for b in bb:
                direct = lengths.get(b,0)
                if direct > min(fuel,2*hp):
                    t = self.task(kind,a,b,fuel,hp,site,direct)
                    require(t["length"] <= total, "service task length")
                    return t

    def physical(self, task, row):
        """Replay recorded commands, including waits, wall contacts and service events."""
        ride_check(task,row)
        at, target = tuple(task["a"]), tuple(task["b"])
        f,h = task["fuel"],task["health"]
        seen, events = {at}, []
        hit = again = 0
        terminal = None
        for i,k in enumerate(row["commands"],1):
            require(terminal is None, "command after terminal")
            dest = self.neighbors(at)[ord(k)-48]
            f -= 1
            h -= 1-i%2
            if dest is None:
                hit += 1
            else:
                at = dest
                again += at in seen
                seen.add(at)
                tile = self.kind[at]
                if tile in "FR":
                    events.append([i,tile])
                    if tile == "F":
                        f = 100
                    else:
                        h = 100
            terminal = ("SUCCESS" if at == target else "EMPTY" if f == 0 else
                        "BROKEN" if h == 0 else "LIMIT" if i == self.limit else None)
        same([row["status"],row["bumps"],row["repeats"],row["services"]],
             [terminal,hit,again,events], "physical record")


class Library:
    def __init__(self, rows):
        self.info = {c["name"]:c for c in rows}
        self.names = list(self.info)

    @lru_cache(maxsize=64)
    def board(self, name):
        return Board(self.info[name])


def layout(cfg, draws, kinds):
    stage = cfg["stage"]
    if stage > 3:
        return {}
    slots = [j for j,k in enumerate(kinds) if k == "short"]
    wave,part = divmod(draws,32)
    require(part == 0 and len(kinds) == 32, "unaligned roles")
    random.Random(seed("direction","slots",wave)).shuffle(slots)
    if stage == 1:
        require(len(slots)==32, "touch allocation")
        return {s:MOVES[i%8] for i,s in enumerate(slots)}
    require(len(slots) == (32 if stage == 2 else 24), "short allocation")
    inside = wave - ((48 if stage==2 else 112) if cfg["waves"]==8 else 1)
    require(0 <= inside < 64, "radius origin")
    cycle = (2,3,4) if stage == 2 else (2,3,4,5,6,8)
    r = cycle[inside % len(cycle)]
    counts = 4 if stage == 2 else 3
    result = {}
    for j,k in enumerate(slots[:len(slots)//2]):
        quadrant, form = divmod(j,counts)
        dx,dy = MOVES[quadrant+4]
        result[k] = (dx*(r-int(form==2)),dy*(r-int(form==1)))
    return result


def variant(lib, cfg, vec, uid, substitute):
    rng = random.Random(seed("direction","exercise",uid))
    order = lib.names.copy()
    rng.shuffle(order)
    if substitute and cfg["stage"] != 1:
        r = rng.choice(cfg["radii"])
        slack = rng.randint(0,min(6,1+r//3))
        task = lib.board(order[0]).ordinary(rng,r,slack)
        require(task["mode"] == "near", "C3 fallback")
        return task,dict(slot="substitute",radius=r,slack=slack)
    dx,dy = vec
    radius = max(abs(dx),abs(dy))
    first = cfg["stage"] == 1
    require(first == (radius==1) and (first or abs(dx)+abs(dy)>radius), "target bound")
    for j,name in enumerate(order,1):
        m = lib.board(name)
        starts = list(m.open)
        rng.shuffle(starts)
        for a in starts:
            b = a[0]+dx,a[1]+dy
            if m.kind.get(b,"#") not in ".AB":
                continue
            if first:
                if m.neighbors(a)[MOVES.index(vec)] != b:
                    continue
            elif m.distance(a,radius,stop=b).get(b) != radius:
                continue
            else:
                d4 = m.distance(a,2*radius,axes=True,stop=b).get(b,0)
                require(radius < d4 <= 2*radius, "axial bound")
            task = m.task("near",a,b,1 if first else 2*radius,radius)
            require(task["length"] == task["direct"] == radius, "bad d8")
            return task,dict(slot="touch" if first else "gain",offset=vec,radius=radius,trials=j)
    raise ValueError("unfilled direction")


class Draws:
    """Rebuild the order of every card and repeat without using the task generator."""
    def __init__(self, lib, arm, old):
        self.lib = lib
        self.names = lib.names
        self.arm = arm
        self.sampler = random.Random(seed("course", "tasks"))
        self.order = random.Random(seed("course", "decks"))
        self.pools = {"original": [], "short": [], "service": []}
        self.retry, self.history = deque(maxlen=128), deque(maxlen=128)
        self.draws = self.request = self.stage = 0
        if old is not None:
            self.order.setstate(old["order"])
            self.sampler.setstate(old["sampler"])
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
        slots = layout(cfg,self.draws,order)
        rng = self.sampler
        for j,(g,k) in enumerate(zip(groups,order,strict=True)):
            check_task(g["task"])
            ticket = dict(ordinal=self.draws,request=k)
            expected = None
            if j in slots:
                require(k=="short", "reserved slot")
                expected, detail = variant(self.lib,cfg,slots[j],self.draws,self.arm=="plain22")
                ticket.update(detail)
            elif k == "original":
                expected = self.lib.board(self.draw(k)).native()
            elif k == "service":
                symbol = "FR"[self.request%2]
                angle = self.request//2 % 8
                self.request += 1
                lead = rng.randint(1,cfg["lead"])
                leave = rng.randint(2,cfg["leave"])
                for count in range(1,13):
                    m = self.lib.board(self.draw(k))
                    expected = m.station(rng,symbol,lead,leave,angle)
                    if expected is not None:
                        break
                ticket.update(kind=symbol,angle=angle,lead=lead,leave=leave,trials=count)
            elif k == "retry" and self.retry:
                expected = self.retry.popleft()
                ticket["repeated"] = True
            if expected is None:
                m = self.lib.board(self.draw("short"))
                r = rng.choice(cfg["radii"])
                slack = rng.randint(0,min(6,1+r//3))
                expected = m.ordinary(rng,r,slack)
                ticket.update(radius=r,slack=slack)
            same(ticket,g["issued"],"exact draw or slot")
            same(expected,g["task"],"different exercise")
            require(len(g["rides"]) == 8, "eight trials")
            card = self.lib.board(expected["source"])
            for row in g["rides"]:
                card.physical(expected,row)
            self.draws += 1
        for g in groups:
            if g["issued"]["request"] == "retry":
                continue
            good = sum(r["success"] and r["steps"] <= g["task"]["length"]+1 for r in g["rides"])
            if good < 4:
                self.retry.append(g["task"])

    def verify(self,q):
        require(not self.history, "fixed history")
        expected = dict(mode="adaptive",stage=self.stage,order=self.order.getstate(),
                        pools=self.pools,retry=list(self.retry),history=[],request=self.request,
                        draws=self.draws,sampler=self.sampler.getstate())
        same(q,expected,"queue, draws, sampler and deck state")


def decode_scores(hexadecimal, n, np):
    require(isinstance(hexadecimal,str) and len(hexadecimal)==64*n and
            re.fullmatch("[0-9a-f]+",hexadecimal),"f32 score encoding")
    a = np.frombuffer(bytes.fromhex(hexadecimal),dtype="<f4").reshape(n,8)
    require(np.isfinite(a).all() and (a<=1e-6).all() and
            np.max(np.abs(np.exp(a.astype(np.float64)).sum(axis=1)-1)) <= 2e-6, "invalid log probabilities")
    return a


def winner(rides, sampled):
    require(len(rides)==8, "touch width")
    if not sampled:
        same([r["commands"][0] for r in rides],list("01234567"), "coverage")
    index = [j for j,z in enumerate(rides) if z["success"] and z["steps"]==1]
    require(sampled or len(index)==1, "unique direct hit")
    if not index:
        return None
    selected = rides[index[0]]["commands"]
    require(all(rides[j]["actual_return"]==1. and rides[j]["status"]=="SUCCESS" and
                rides[j]["commands"]==selected for j in index), "one-step label")
    return index[0]


def check_ce(stats,contributing,shuffle,total,np):
    n = len(contributing)
    norms,losses = [],[]
    ce = stats["ce"]
    require(len(ce)==(2 if n else 0), "CE epochs")
    expected = {"ce","used","informative","transitions","loss","updates","clipped","max_grad","nonzero"}
    if n:
        require(is_sha(stats["first_grad"]), "first CE gradient")
        expected.add("first_grad")
    require(set(stats)==expected,"CE stats fields")
    for epoch,part in enumerate(ce):
        require(set(part)=={"ids","actions","scores","norm","loss"}, "CE fields")
        shuffle.shuffle(contributing)
        ids,actions,behavior = zip(*contributing,strict=True)
        same(part["ids"],ids,"shuffled CE ids")
        same(part["actions"],actions,"shuffled CE labels")
        logp = decode_scores(part["scores"],n,np).astype(np.float64)
        if epoch==0:
            initial = np.asarray(behavior,dtype=np.float64)*.8
            initial -= np.logaddexp.reduce(initial,axis=1,keepdims=True)
            require(np.max(np.abs(initial-logp)) < 2e-4, "CE initial probability mismatch")
        expected_loss = -math.fsum(logp[i,a] for i,a in enumerate(actions))/n
        loss,norm = part["loss"],part["norm"]
        require(type(loss) is float and loss >= 0 and math.isfinite(loss) and
                math.isclose(loss,expected_loss,rel_tol=3e-6,abs_tol=1e-10), "CE mean NLL")
        require(type(norm) is float and math.isfinite(norm) and norm >= 0,"CE gradient norm")
        losses.append(loss)
        norms.append(norm)
    for k,v in dict(used=n,informative=n,transitions=total,loss=sum(losses)/2,updates=len(ce),
                    clipped=0.,max_grad=max(norms,default=0.),nonzero=sum(x>0 for x in norms)).items():
        same(stats[k],v,"CE "+k)
    return len(ce)


def check_touch(w,shuffle,comparison,arm,np):
    sampled = arm=="sample14"
    def rng(tag, key):
        return np.random.Generator(np.random.PCG64(seed(comparison,tag,key)))
    first,tail,items,rows = [],[],[],[]
    for g in w["groups"]:
        require(set(g)=={"issued","task","rides","scores","choice"}, "touch group")
        uid = g["issued"]["ordinal"]
        rides = g["rides"]
        choice = winner(rides,sampled)
        same(g["choice"],choice,"first observed hit")
        log = g["scores"]
        require(isinstance(log,list) and log,"touch scores")
        initial = decode_scores(log[0],1,np)[0]
        if choice is not None:
            items.append((uid,int(rides[choice]["commands"][0]),initial))
        counts = Counter()
        streams = []
        expected = []
        for j,row in enumerate(rides):
            if sampled:
                gen = rng("first",f"{uid}.{j}")
                a = int((initial+gen.gumbel(size=8)).argmax())
                require(a==int(row["commands"][0]), "first sample")
                first.append(gen.bit_generator.state)
            else:
                a = j
            streams.append(rng("tail",f"{uid}.{a}.{counts[a]}"))
            counts[a] += 1
            expected.extend((step,j) for step in range(1,row["steps"]))
        for (t,j),rec in zip(sorted(expected),log[1:],strict=True):
            require(type(rec)==list and len(rec)==3,"tail triple")
            same(rec[:2],[j,t],"tail schedule")
            logp = decode_scores(rec[2],1,np)[0]
            cmd = int((logp+streams[j].gumbel(size=8)).argmax())
            require(cmd==int(rides[j]["commands"][t]),"tail command")
        tail.extend(g.bit_generator.state for g in streams)
        rows.extend(rides)
    require(digest(pack(dict(first=first,tail=tail)))==w["noise"],"touch RNG")
    updates = check_ce(w["stats"],items,shuffle,sum(r["steps"] for r in rows),np)
    return rows,updates


def check_wave(w, shuffle, comparison, np, cfg, arm):
    require(set(w)=={"groups","stats","noise"} and len(w["groups"])==32, "wave fields")
    if cfg["stage"]==1:
        return check_touch(w,shuffle,comparison,arm,np)
    rows = []
    transitions = used = informative = 0
    noise = []
    for group in w["groups"]:
        ordinal = group["issued"]["ordinal"]
        rides = group["rides"]
        require(len(rides) == 8, "incomplete group")
        for j, row in enumerate(rides):
            require(set(group)=={"task","issued","rides"}, "GRPO group")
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
    require(set(stats)==({"used","informative","transitions","updates","loss","clipped",
                          "max_grad","nonzero","initial_logp_error","checked"} |
                         ({"first_grad"} if used else set())), "GRPO fields")
    for k, v in dict(transitions=transitions, used=used, informative=informative, updates=updates).items():
        same(stats[k], v, "GRPO count " + k)
    require(integer(stats["nonzero"]) and stats["nonzero"] <= updates and 0 <= stats["clipped"] <= 1
            and stats["max_grad"] >= 0 and math.isfinite(stats["max_grad"]) and math.isfinite(stats["loss"]), "training diagnostics")
    if used:
        require(0 <= stats["initial_logp_error"] < .0002 and is_sha(stats["first_grad"])
                and integer(stats["checked"], 1) and stats["checked"] <= transitions, "policy consistency")
        permutation = list(range(used))
        for _ in range(2):
            shuffle.shuffle(permutation)
    else:
        require(stats["loss"] == stats["max_grad"] == stats["clipped"] == stats["initial_logp_error"] == stats["checked"] == 0, "inactive GRPO")
    return rows, updates


def check_state(state, prior_parts, cfg, nonzero, torch, arch, delta):
    n = state["counts"]["updates"]
    net, opt = state["model"], state["adam"]
    require(net and all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in net.values()),
            "model dtype or finite")
    check_net(net,arch)
    if nonzero:
        require(logical(net) != prior_parts["model"], "no model change")
    if not delta:
        require(logical(net)==prior_parts["model"] and logical(state["shuffle"])==prior_parts["shuffle"],
                "idle parameters or permutation changed")
        if cfg["stage"] == 1:
            require(logical(opt)==prior_parts["adam"], "empty touch changed Adam")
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


def check_net(net, arch):
    direction = arch=="direction"
    shapes = [(6,9,3),(6,), (24,20 if direction else 14),(24,),
              (4 if direction else 3,24),(4 if direction else 3,),
              (96,243 if direction else 221),(96,),(96,96),(96,),
              (1 if direction else 2,96),(1 if direction else 2,)]
    keys = ["kernel","bias"]+[f"{layer}.{i}.{key}" for layer in ("keys","fuse")
                               for i in ([0,2] if layer=="keys" else [0,2,4]) for key in ("weight","bias")]
    require(list(net)==keys and [tuple(t.shape) for t in net.values()]==shapes, "policy shapes and order")
    require(sum(t.numel() for t in net.values())==(33605 if direction else 31421),"parameter count")


def comparison_checks(work,args,reg,entry,waves):
    """Prior accepted arms are read by this external checker only, in the same lane."""
    if args.lane == "pilot":
        ref = "continuous" if args.arm=="restart" else None
    else:
        ref = {"equal54":"sample14","a54":"equal54","plain22":"a54"}.get(args.arm)
    i = args.index
    if not ref or i > (14 if args.arm=="equal54" else 22):
        return
    gate = record(work/"gates"/ref/f"{i:04d}.json")
    require(is_sha(gate["meta"]) and gate["verdict"]=="pass" and
            gate["reviewer_sha"]==reg["checker"] and gate["arm"]==ref and
            gate["lane"]==args.lane and gate["index"]==i and gate["code"]==PIN,"control reference")
    run = work/"runs"/ref
    r = record(run/"registration.json",gate["registration"])
    require(r["arm"]==ref and r["code"]==PIN and r["learn"]==L and
            r["seed"]==96203 and r["cuda"]==reg["cuda"],"reference conditions")
    if ref!="equal54":
        same(reg["initial"], r["initial"],"same-architecture initialization")
    folder, = [f for f in path(run/"attempts").iterdir()
               if (f/"COMMIT").exists() and record(f/"COMMIT")["meta"]==gate["meta"]]
    rm = record(folder/"meta.json",gate["meta"])
    require(rm["index"]==i and rm["registration"]==gate["registration"] and
            rm["parts"]["model"]==gate["model"],"reference metadata")
    rw = read_waves((folder,rm,None))
    if args.arm=="restart" or (args.arm=="plain22" and i <= 6):
        actual = entry[1]
        same(actual["parts"],rm["parts"],"paired states")
        same(actual["counts"],rm["counts"],"paired budget")
        for key in ["groups.z","report.json"]:
            raw(folder/key,rm["files"][key])
            same(actual["files"][key],rm["files"][key],"paired "+key)
    for a,b in zip(waves,rw,strict=True):
        for x,y in zip(a["groups"],b["groups"],strict=True):
            if args.arm=="plain22" and y["issued"].get("slot")=="gain":
                require(x["issued"]["slot"]=="substitute" and
                        x["issued"]["ordinal"]==y["issued"]["ordinal"], "intervention alignment")
            else:
                same([x["issued"],x["task"]],[y["issued"],y["task"]],"common course assignment")


def synthetic():
    """Only tiny invented fixtures. No experiment inputs, outputs, or model calls."""
    import copy
    import numpy as np
    rejected = []
    def bad(name, call):
        try:
            call()
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError("accepted "+name)

    m = Board(dict(name="toy",grid=["AF.B",".#..","..R."],fuel=1,health=2))
    t = m.native()
    require(t["length"]==t["direct"]==3 and m.neighbors((0,0))[5] is None,"test corner")
    row = dict(status="SUCCESS",success=True,commands="111",steps=3,refuels=1,repairs=0,
               repeats=0,bumps=0,diagonal=0,services=[[1,"F"]],actual_return=1.)
    m.physical(t,row)
    for k,val in (("services",[[2,"F"]]),("bumps",1),("commands","115"),("actual_return",.99)):
        bad(k,lambda: m.physical(t,{**row,k:val}))
    require(Board(dict(name="long",grid=["A.B","F.."],fuel=1,health=4)).native()["length"]==3,
            "detour through station")
    base = plan(False,"a54")
    require([len(plan(False,arm)) for arm in COURSES]==[14,54,54,22],"course lengths")
    require([p["stage"] for p in plan(True,"restart")]==[1,2],"pilot transition")
    bad("pilot scope",lambda:plan(True,"a54"))
    bad("ordinal",lambda:layout(base[0],1,["short"]*32))
    for k in (0,6,14):
        cfg = base[k]
        kinds = ["service"]*cfg["service"]+["short"]*(32-cfg["service"])
        picked = layout(cfg,k*8*32,kinds)
        require(len(picked)=={0:32,6:16,14:12}[k] and all(kinds[j]=="short" for j in picked),"quota")
    require(set(picked.values())=={(x*u,y*v) for u,v in MOVES[4:] for x,y in [(2,2),(2,1),(1,2)]},
            "direction offsets")
    sample = dict(name="open",grid=["A.......B"]+["........."]*8,fuel=1,health=1)
    lib = Library([sample])
    for off in MOVES:
        q,detail = variant(lib,base[0],off,0,False)
        require(q["length"]==1 and detail["slot"]=="touch","one-hop")
    q,detail = variant(lib,base[6],(4,-3),1,False)
    require(q["length"]==4 and q["fuel"]==8 and detail["slot"]=="gain","strict gain")
    q,detail = variant(lib,base[6],(4,-3),1,True)
    require(detail["slot"]=="substitute","ordinary replacement")
    bad("impossible gain",lambda:variant(lib,base[6],(4,0),1,False))

    z = np.full((1,8),-math.log(8),dtype="<f4")
    def fixture(sampled):
        first,tail,groups,examples = [],[],[],[]
        for uid in range(32):
            rides,seen = [],Counter()
            for j in range(8):
                if sampled:
                    rng = np.random.default_rng(seed("course","first",f"{uid}.{j}"))
                    a = int(rng.gumbel(size=8).argmax())
                    first.append(rng.bit_generator.state)
                else:
                    a = j
                start = np.random.default_rng(seed("course","tail",f"{uid}.{a}.{seen[a]}"))
                seen[a] += 1
                tail.append(start.bit_generator.state)
                good = a==uid%8
                rides.append(dict(commands=str(a),steps=1,success=good,
                                  status="SUCCESS" if good else "EMPTY",actual_return=float(good)))
            chosen = next((j for j,u in enumerate(rides) if u["success"]),None)
            if chosen is not None:
                examples.append((uid,uid%8))
            groups.append(dict(issued=dict(ordinal=uid),choice=chosen,scores=[z.tobytes().hex()],task={},rides=rides))
        gen = random.Random(99)
        ce = []
        n = len(examples)
        for k in range(2):
            gen.shuffle(examples)
            ids,labels = zip(*examples)
            ce.append(dict(ids=list(ids),actions=list(labels),scores=z.tobytes().hex()*n,loss=-float(z[0,0]),norm=1.))
        return dict(groups=groups,noise=digest(pack(dict(first=first,tail=tail))),
                    stats=dict(used=n,informative=n,clipped=0.,transitions=256,loss=-float(z[0,0]),updates=2,
                               max_grad=1.,nonzero=2,first_grad="0"*64,ce=ce))
    def check(w,a="equal54"):
        return check_touch(w,random.Random(99),"course",a,np)
    complete = fixture(False)
    require(check(complete)[1]==2 and check(fixture(True),"sample14")[1]==2,"CE waves")
    # A sampled rollout with an extra recorded command checks independent tail streams.
    tail_wave = copy.deepcopy(complete)
    chosen = tail_wave["groups"][0]
    gen = np.random.default_rng(seed("course","tail","0.1.0"))
    cmd = int(gen.gumbel(0,1,size=8).argmax())
    chosen["rides"][1].update(steps=2,commands="1"+str(cmd))
    chosen["scores"].append([1,1,z.tobytes().hex()])
    states = [np.random.default_rng(seed("course","tail",f"{i}.{a}.0")).bit_generator.state
              for i in range(32) for a in range(8)]
    states[1] = gen.bit_generator.state
    tail_wave["noise"] = digest(pack(dict(first=[],tail=states)))
    tail_wave["stats"]["transitions"] += 1
    check(tail_wave)
    chosen["rides"][1]["commands"] = "1"+str((cmd+1)%8)
    bad("tail action",lambda:check(tail_wave))
    chosen["scores"][1][1] = 2
    bad("tail order",lambda:check(tail_wave))
    for route,value in [
        (["noise"],"1"*64),(["stats","first_grad"],""),(["stats","transitions"],255),
        (["groups",0,"choice"],2),(["groups",2,"scores",0],"00"*32),
        (["groups",4,"rides",4,"success"],False),(["groups",0,"rides",7,"commands"],"3"),
        (["stats","ce",0,"actions",0],44),(["stats","ce",1,"ids",0],-1),
        (["stats","ce",1,"norm"],-1.),(["stats","ce",0,"loss"],2.),
        (["stats","ce",0,"scores"],"00"*32*32)]:
        w = copy.deepcopy(complete)
        p = w
        for key in route[:-1]:
            p = p[key]
        p[route[-1]] = value
        bad(str(route),lambda:check(w))
    idle = dict(ce=[],used=0,informative=0,updates=0,transitions=256,
                clipped=0.,nonzero=0,max_grad=0.,loss=0.)
    rg = random.Random(39)
    saved = rg.getstate()
    require(check_ce(idle,[],rg,256,np)==0 and rg.getstate()==saved,"flat")
    bad("idle step",lambda:check_ce({**idle,"updates":1},[],rg,256,np))
    draw = Draws(lib,"a54",None)
    group = dict(issued={"ordinal":0},task={},rides=[dict(steps=1,actual_return=0.) for _ in range(8)])
    gh = [copy.deepcopy(group) for _ in range(32)]
    states = []
    for i,g in enumerate(gh):
        g["issued"]["ordinal"] = i
        for j in range(8):
            noise = np.random.default_rng(seed("course","action",f"{i}.{j}"))
            noise.gumbel(size=8)
            states.append(noise.bit_generator.state)
    idle.pop("ce")
    idle.update(initial_logp_error=0.,checked=0)
    gw = dict(groups=gh,stats=idle,noise=digest(pack(states)))
    def grpo():
        check_wave(gw,rg,"course",np,base[6],"a54")
    grpo()
    require(saved==rg.getstate(),"GRPO flat permutation")
    gh[1]["rides"][0]["actual_return"]=1.
    bad("hidden GRPO signal",grpo)
    idle.update(updates=2,informative=1,used=8,checked=1,first_grad="0"*64)
    grpo()
    idle["updates"]=4
    bad("GRPO updates",grpo)
    test = dict(order=draw.order.getstate(),sampler=draw.sampler.getstate(),mode="adaptive",
                stage=0,pools=draw.pools,history=[],retry=[],request=0,draws=0)
    draw.verify(test)
    test["sampler"]=random.Random(42).getstate()
    bad("queue sampler",lambda:draw.verify(test))
    print("SYNTHETIC PASS",len(rejected),"rejected",flush=True)



def verify(args, *, full=None):
    import numpy as np
    import torch

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" and not torch.cuda.is_initialized(), "GPU access")
    torch.set_num_threads(1)
    work = path(ROOT / "exec" / args.lane)
    run = path(work / "runs" / args.arm)
    pilot = args.lane == "pilot"
    comparison = "pilot" if pilot else "course"
    deployment(work,args.code)
    reg = record(run / "registration.json", args.registration)
    schedule = plan(pilot,args.arm)
    expected_arch = "d4" if args.arm in ("sample14","equal54") else "direction"
    require(set(reg)=={"arm","code","learn","seed","plan","mode","architecture","initial","cuda","checker"} and
            reg["arm"]==args.arm and reg["code"]==args.code and reg["seed"]==96203 and
            reg["mode"]=="adaptive" and reg["architecture"]==expected_arch, "registration")
    require(set(reg["initial"]) == PARTS and all(is_sha(v) for v in reg["initial"].values()),
            "initial fingerprints")
    require(reg["checker"] == digest(raw(ROOT / "control/review_block.py")), "checker pin")
    profile = reg["cuda"]
    require(profile.get("torch")=="2.8.0+cu129" and profile.get("cuda")=="12.9" and
            profile.get("numpy")=="2.2.6" and profile.get("gpu")=="NVIDIA GeForce RTX 3050 Ti Laptop GPU" and
            profile["deterministic"] is True and profile["tf32"] is False
            and profile["threads"] == [1, 1] and profile["device"] == 0, "registered device")
    same(reg["plan"], schedule, "registered course")
    require(1 <= args.index <= len(schedule), "block number")
    cfg = schedule[args.index-1]
    require(reg["learn"] == "28aef39c080e39114651844303446747316276613b9d6775bba3a21426a66354",
            "learn pin")
    cards = json.loads(raw(work / "data/learn/rows.json", reg["learn"]))
    names = [row["name"] for row in cards]
    families = [row["family"] for row in cards]
    lib = Library(cards)
    require(len(names) == len(set(names)) == 900 and len(set(families)) == 10
            and families == families[:10]*90, "learn roster")
    entries, gate = receipt_chain(work, run, args,full=full)
    _, meta, report = entries[-1]
    state = load_state(entries[-1])
    waves = read_waves(entries[-1])
    require(len(waves) == cfg["waves"] and report["stage"] == cfg["stage"], "block schedule")
    comparison_checks(work,args,reg,entries[-1],waves)
    before = dict.fromkeys(COUNTS, 0)
    prev_parts = reg["initial"]
    previous_queue = None
    shuffle = random.Random(seed(comparison, "permute"))
    if len(entries) > 1:
        prior = load_state(entries[-2])
        check_net(prior["model"],expected_arch)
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
                       actions=dict(next=0, comparison=comparison, algorithm="touch116+PCG64.Gumbel"))
        for k, v in initial.items():
            require(logical(v) == prev_parts[k], "initial " + k)
    draws = Draws(lib,args.arm,previous_queue)
    rows = []
    nonzero = informed = 0
    start_updates = before["updates"]
    for w in waves:
        draws.wave(w["groups"], cfg)
        batch, updates = check_wave(w,shuffle,comparison,np,cfg,args.arm)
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
                               algorithm="touch116+PCG64.Gumbel"), "action cursor")
    require(shuffle.getstate() == state["shuffle"], "permutation RNG")
    draws.verify(state["queue"])
    check_state(state,prev_parts,cfg,nonzero,torch,expected_arch,before["updates"]-start_updates)
    require(not torch.cuda.is_initialized(), "unexpected CUDA context")
    require(record(run/"registration.json",args.registration)==reg,"registration changed")
    for n,z in meta["files"].items():
        raw(entries[-1][0]/n,z)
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
    if sys.argv[1:]==["--synthetic"]:
        synthetic()
        return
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
    require(not args.publish or args.lane=="pilot","publish course with review_stage only")
    gate, dest = verify(args)
    data = pack(gate)
    if args.publish:
        publish(dest, data)
    print(pack(dict(published=args.publish, gate=gate, sha256=digest(data))).decode())


if __name__ == "__main__":
    main()
