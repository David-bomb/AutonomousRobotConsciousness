"""Whole-world search. The only episode information accepted here is a public view."""

from collections import Counter
import hashlib
import itertools
import json
import random


OFF = ((0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1))
INF = float("inf")
MODES = ("both", "F", "R", "none")


def public(view):
    return {"memory": list(view.memory), "window": list(view.window), "position": list(view.position),
            "dx": view.dx, "dy": view.dy, "fuel_distance": view.fuel_distance, "repair_distance": view.repair_distance,
            "last_move": None if view.last_move is None else list(view.last_move.value), "moved": view.moved}


def shift(bits, delta):
    return bits << delta if delta >= 0 else bits >> -delta


class Scene:
    def __init__(self, observation):
        self.obs = observation
        rows = observation["memory"]
        self.w, self.h = len(rows[0]), len(rows)
        self.stride = self.w + 2
        x, y = observation["position"]
        self.pos = self.bit(x, y)
        self.goal_xy = (x + observation["dx"], y + observation["dy"])
        self.goal = self.bit(*self.goal_xy)
        self.readings = (observation["fuel_distance"], observation["repair_distance"])
        self.steps = [dx + dy * self.stride for dx, dy in OFF]
        self.neighbors = [self.bit(x + dx, y + dy) for dx, dy in OFF]
        self.known = self.unknown = 0
        self.sites = [0, 0]
        self.site_xy = [[], []]
        for j, row in enumerate(rows):
            for i, char in enumerate(row):
                cell = self.bit(i, j)
                if char == "?" and cell != self.goal:
                    self.unknown |= cell
                elif char != "#":
                    self.known |= cell
                if char in "FR":
                    kind = "FR".index(char)
                    self.sites[kind] |= cell
                    self.site_xy[kind].append((i, j))
        if not self.known & self.goal:
            raise ValueError("the public goal cannot be a wall")
        self.high = self.known | self.unknown
        self.seed = int.from_bytes(hashlib.sha256(json.dumps(
            [86002, rows, x, y, *self.goal_xy], separators=(",", ":")).encode()).digest()[:8], "little")

    def bit(self, x, y):
        return 1 << (x + y * self.stride) if 0 <= x < self.w and 0 <= y < self.h else 0

    def board(self, free):
        rows = []
        for y, row in enumerate(self.obs["memory"]):
            line = []
            for x, ch in enumerate(row):
                if (x, y) == self.goal_xy:
                    ch = "B"
                elif ch == "?":
                    ch = "." if self.bit(x, y) & free else "#"
                line.append(ch)
            rows.append("".join(line))
        return rows


class Graph:
    def __init__(self, scene, free):
        self.scene = scene
        self.free = free
        s = scene.stride
        # Destination masks. All boards have two implicit wall columns after each row.
        diag_ne = free & shift(free, 1) & shift(free, -s) & shift(free, 1-s)
        diag_se = free & shift(free, 1) & shift(free, s) & shift(free, 1+s)
        self.land = (free, free, free, free, diag_ne, diag_se,
                     shift(diag_ne, s-1), shift(diag_se, -1-s))

    def advance(self, front):
        s = self.scene.stride
        a, b, c, d = self.land[4:]
        axis = ((front >> s) | (front << 1) | (front << s) | (front >> 1)) & self.free
        return axis | ((front >> (s-1)) & a) | ((front << (s+1)) & b) | ((front << (s-1)) & c) | ((front >> (s+1)) & d)

    def sensors(self):
        sites = self.scene.sites
        result = [None, None]
        pending = [i for i in range(2) if sites[i]]
        front = seen = self.scene.pos
        depth = 0
        while front and pending:
            for i in list(pending):
                if front & sites[i]:
                    result[i] = depth
                    pending.remove(i)
            if pending:
                front = self.advance(front) & ~seen
                seen |= front
                depth += 1
        return tuple(result)

    def first_costs(self, address):
        scene = self.scene
        target = scene.bit(*address)
        costs = [INF] * 8
        if not target & self.free or target == scene.pos:
            return costs
        traversable = self.free if target == scene.goal else self.free & ~scene.goal
        possible = self.advance(scene.pos) & traversable
        neighbors = scene.neighbors
        front = seen = target
        depth = 0
        while front and possible:
            hit = front & possible
            if hit:
                for i, cell in enumerate(neighbors):
                    if cell & hit:
                        costs[i] = depth + 1
                possible &= ~hit
            front = self.advance(front) & ~seen & traversable
            seen |= front
            depth += 1
        return costs


def optimal(costs):
    best = min(costs)
    return sum(1 << i for i, val in enumerate(costs) if val == best) if best < INF else 0


def certified(lower, upper):
    yes = no = 0
    best_upper = min(upper)
    for i, (lo, hi) in enumerate(zip(lower, upper)):
        if hi < INF and hi <= min(lower[:i] + lower[i+1:]):
            yes |= 1 << i
        if lo > best_upper:
            no |= 1 << i
    return yes, no


def compatible_bounds(observed, opt, cons):
    value = INF if observed is None else observed
    lower = INF if opt is None else opt
    upper = INF if cons is None else cons
    return lower <= value <= upper


def matched(mode, checks):
    return (mode not in ("both", "F") or checks[0]) and (mode not in ("both", "R") or checks[1])


def proposals(scene, budget, exhaustive):
    rng = random.Random(scene.seed)
    bits = []
    remaining = scene.unknown
    while remaining:
        bit = remaining & -remaining
        bits.append(bit)
        remaining ^= bit
    if exhaustive:
        if len(bits) > 8:
            raise ValueError("exhaustive enumeration is limited to 8 free variables")
        for flags in itertools.product((False, True), repeat=len(bits)):
            free = scene.known | sum(b for b, flag in zip(bits, flags) if flag)
            yield free, free, free
        return
    rng.shuffle(bits)
    x, y = scene.obs["position"]
    def proximity(bit):
        j, i = divmod(bit.bit_length()-1, scene.stride)
        return max(abs(j-y), abs(i-x))
    bits.sort(key=proximity)
    for node in range(1, budget+1):
        choices = bin(node)[3:]
        if len(choices) > len(bits):
            break
        low, high = scene.known, scene.high
        for bit, flag in zip(bits, choices):
            if flag == "1":
                low |= bit
            else:
                high &= ~bit
        n = scene.high.bit_length()
        sample = rng.getrandbits(n)
        if node % 3 == 1:
            sample |= rng.getrandbits(n)
        elif node % 3 == 2:
            sample &= rng.getrandbits(n)
        yield low, high, low | ((high ^ low) & sample)


def search(scene, address, budget, modes=MODES, exhaustive=False):
    # This cache dies with the query; the proposal schedule is independent of sensor readings.
    evaluated = {}
    def probe(free):
        if free not in evaluated:
            graph = Graph(scene, free)
            costs = graph.first_costs(address)
            evaluated[free] = (graph.sensors(), optimal(costs), costs)
        return evaluated[free]
    lo_costs = probe(scene.high)[2]
    hi_costs = probe(scene.known)[2]
    sure_yes, sure_no = certified(lo_costs, hi_costs)
    sampled = {m: set() for m in modes}
    pruned = Counter()
    nodes = 0
    for low, high, guess in proposals(scene, budget, exhaustive):
        nodes += 1
        upper = probe(low)[0]
        lower = probe(high)[0]
        bounded = [compatible_bounds(reading, l, u) for reading, l, u in zip(scene.readings, lower, upper)]
        candidates = (low, high, guess)
        # Identical whole-board budget for all modes, including controls on pruned branches.
        for free in candidates:
            readings, _, _ = probe(free)
            checks = tuple(a == b for a, b in zip(readings, scene.readings))
            for mode in modes:
                if matched(mode, checks):
                    if not matched(mode, bounded):
                        raise AssertionError("incorrect monotone pruning")
                    sampled[mode].add(free)
        for mode in modes:
            pruned[mode] += int(not matched(mode, bounded))
    summaries = {}
    for mode in modes:
        representatives = {}
        unreachable = 0
        for free in sorted(sampled[mode]):
            readings, mask, _ = evaluated[free]
            if not mask:
                unreachable += 1
                continue
            if sure_yes & ~mask or sure_no & mask:
                raise AssertionError("route certificate contradicts a complete witness")
            representatives.setdefault(mask, free)
        pairs = list(itertools.combinations(representatives, 2))
        strong = next(((a, b) for a, b in pairs if not a & b), None)
        pair = strong or next(iter(pairs), None)
        any_yes = any_no = 0
        for mask in representatives:
            any_yes |= mask
            any_no |= 255 ^ mask
        summaries[mode] = {
            "accepted": len(sampled[mode]), "unreachable_or_at_address": unreachable,
            "distinct_sets": sorted(representatives), "pruned": pruned[mode],
            "kind": "strong" if strong else "weak" if pair else "no_pair",
            "yes_mask": any_yes, "no_mask": any_no,
            "pair": [(m, scene.board(representatives[m]), evaluated[representatives[m]][0]) for m in pair] if pair else [],
        }
    return {"nodes": nodes, "boards": len(evaluated), "universal_yes": sure_yes, "universal_no": sure_no,
            "complete": exhaustive, "budget_exhausted": not exhaustive,
            "modes": summaries}
