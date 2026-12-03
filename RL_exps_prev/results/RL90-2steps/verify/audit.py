"""Независимая проверка геометрий, штатных ресурсов, физики и архивной conservative."""
import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path


DIPLOM = Path(__file__).resolve().parents[3]
if not (DIPLOM / "maze").is_dir():
    DIPLOM = Path("C:/Users/David/University/Diplom")
HERE = Path(__file__).resolve().parent
# SHA256 после нормализации CRLF в LF из E-0013 и E-0016.
BANKS = {
    "dev": ("results/E-0016/data/dev.jsonl", "4ce3fcd9106332497bf6a6e6ad26040aae303fc297a77dc7606828c5edabe8a6"),
    "I": ("results/ARC-dot/source/ARC-stress-100/maps.jsonl", "ea09b467f486a64ffcabe20086c632da27c9c431e55d017be2732174971ef899"),
    "II": ("results/E-0007/fresh.jsonl", "ed26050bcb1cd455e9fad8a19bd522e82426615ededac10dbf244e91d8c79e64"),
    "III": ("results/E-0009/fresh.jsonl", "daf93cb623f52361a60c89dac63ba29ee99bc6ec6a7231d4effd1ee48d73f9e3"),
}
TRAIN = ("results/E-0016/data/train.jsonl", "524c9b98b433779eb5cf51cbb654fe59c8a15ed78338deae6dd442785e2db0f5")
WEIGHT = "f9bd509a7d4778f4d0e33cd1ad3924f8eb8a0923086c8448b42ac7ebddee35bf"
DIRS = ((0,-1), (1,0), (0,1), (-1,0), (1,-1), (1,1), (-1,1), (-1,-1))


def check(value, reason):
    if not value:
        raise ValueError(str(reason))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def save(path, data):
    raw = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    if path.is_file():
        check(path.read_bytes() == raw, f"Изменение записанного материала {path}")
    else:
        with path.open("xb") as f:
            f.write(raw)


def geom(grid):
    walls = [bytes(35 if c == "#" else 46 for c in row) for row in grid]
    variants = []
    for flip in range(2):
        oriented = walls if flip == 0 else walls[::-1]
        for _ in range(4):
            variants.append(b"\n".join(oriented))
            oriented = [bytes(column)[::-1] for column in zip(*oriented)]
    return sha(min(variants))


def load_banks(train_sources=()):
    rows, inventory, occupied = {}, {}, set()
    specs = {"train": TRAIN, **BANKS}
    for i, (source, fingerprint) in enumerate(train_sources, 1):
        specs[f"extra_train_{i}"] = (source, fingerprint)
    for split, (source, fingerprint) in specs.items():
        raw = (DIPLOM / source).read_bytes()
        normalized = sha(raw.replace(b"\r\n", b"\n"))
        check(normalized == fingerprint, (split, fingerprint, normalized))
        maps = [json.loads(line) for line in raw.splitlines()]
        ids, keys = [], set()
        for case in maps:
            key = geom(case["grid"])
            check(key == case["geometry"] and key not in keys, (split, case["name"]))
            keys.add(key)
            ids.append(case["name"])
        check(len(set(ids)) == len(ids), f"Повтор имени внутри {split}")
        if split in ("train", *BANKS):
            check(len(maps) == (800 if split == "train" else 100), split)
            check(set(Counter(r["tier"] for r in maps).values()) == {len(maps)//4}
                  and {r["tier"] for r in maps} == {"H1","H2","H3","H4"}, split)
        intersection = keys & occupied
        if split.startswith("extra_train_"):
            # A curriculum may revisit an existing training geometry.
            check(not (keys & set.union(*(set(r["geometry"] for r in rows[b]) for b in BANKS))), split)
        else:
            check(not intersection, f"Повтор геометрии между банками в {split}")
        occupied |= keys
        if split in BANKS:
            rows[split] = maps
        inventory[split] = dict(source=str(source), sha256_lf=normalized, sha256_raw=sha(raw),
                                count=len(maps), distinct=len(keys), prior_overlap=len(intersection),
                                sorted_geometry_sha256=sha(encode(sorted(keys))))
    return rows, inventory


class Replay:
    """Скалярный переход по символам карты, независимый от модулей maze."""
    def __init__(self, row, instruments=False):
        self.grid = row["grid"]
        self.h, self.w = len(self.grid), len(self.grid[0])
        self.xy = self.find("A")[0]
        self.goal = self.find("B")[0]
        self.f, self.hlt = row["fuel"], row["health"]
        self.steps = self.refuels = self.repairs = 0
        self.status = "RUNNING"
        self.first = {}
        self.positions = {self.xy}
        self.distances = {sym: self.shortest(self.find(sym)) for sym in "FR"} if instruments else {}

    def find(self, symbol):
        return [(x,y) for y,line in enumerate(self.grid) for x,c in enumerate(line) if c == symbol]

    def open_at(self, x, y):
        return 0 <= x < self.w and 0 <= y < self.h and self.grid[y][x] != "#"

    def target(self, x, y, dx, dy):
        if self.open_at(x+dx, y+dy) and (not (dx and dy) or (self.open_at(x+dx,y) and self.open_at(x,y+dy))):
            return x+dx, y+dy
        return None

    def shortest(self, starts):
        queue = deque(starts)
        lengths = dict.fromkeys(starts, 0)
        while queue:
            xy = queue.popleft()
            for delta in DIRS:
                nxt = self.target(*xy, *delta)
                if nxt is not None and nxt not in lengths:
                    lengths[nxt] = lengths[xy] + 1
                    queue.append(nxt)
        return lengths

    def advance(self, a):
        check(self.status == "RUNNING" and 0 <= a < 8, "Ход после терминала или неверный индекс")
        nxt = self.target(*self.xy, *DIRS[a])
        self.f -= 1
        self.steps += 1
        self.hlt -= int(self.steps % 2 == 0)
        if nxt is not None:
            self.xy = nxt
            self.positions.add(nxt)
            x,y = nxt
            symbol = self.grid[y][x]
            if symbol in "FR":
                self.first.setdefault(symbol, self.steps)
            if symbol == "F":
                self.f = 100
                self.refuels += 1
            if symbol == "R":
                self.hlt = 100
                self.repairs += 1
        if self.xy == self.goal:
            self.status = "SUCCESS"
        elif self.f == 0:
            self.status = "EMPTY"
        elif self.hlt == 0:
            self.status = "BROKEN"
        elif self.steps == 8*self.w*self.h:
            self.status = "LIMIT"
        return nxt is not None

    def outcome(self):
        return dict(outcome=self.status, steps=self.steps, refuels=self.refuels, repairs=self.repairs,
                    final_position=list(self.xy), final=[self.f,self.hlt])


def physical_sanity():
    def run(layout, fuel, health, actions):
        r = Replay(dict(grid=layout, fuel=fuel, health=health))
        for a in actions:
            r.advance(a)
        return r.outcome()
    checks = [
        ((["A#B","..."], 2,1,[5,1]), ("EMPTY",0,0,[0,0],[0,0])),
        ((["A.B"], 2,1,[1,1]), ("SUCCESS",0,0,[2,0],[0,0])),
        ((["A.RFB"], 3,1,[1]*4), ("SUCCESS",1,1,[4,0],[99,99])),
        ((["AR..B"], 10,1,[1,0]), ("RUNNING",0,1,[1,0],[8,99])),
        ((["A..B"], 10,1,[0,0]), ("BROKEN",0,0,[0,0],[8,0])),
        ((["A..","..B"], 2,2,[5,1]), ("SUCCESS",0,0,[2,1],[0,1])),
    ]
    for args, expected in checks:
        result = run(*args)
        check(tuple(result[k] for k in ("outcome","refuels","repairs","final_position","final")) == expected, (args,result))
    return len(checks)


def archived_baseline(rows):
    baseline = DIPLOM/"results/RL-2steps/evaluation/conservative-original-p2"
    weights = DIPLOM/"results/verification-rl80/wave3-conservative/model.pt"
    actual_hash = sha(weights.read_bytes())
    check(actual_hash == WEIGHT, "Подмена исходных весов")
    items, wins = [], {}
    for split, maps in rows.items():
        count = 0
        for row in maps:
            path = baseline/split/(row["name"]+".json")
            archive = json.loads(path.read_bytes())
            check((archive["id"], archive["split"], archive["weights"], archive["period"], archive["geometry"])
                  == (row["name"], split, WEIGHT, 2, row["geometry"]), path)
            check(archive["scenario"] == sha(encode([row["grid"],row["fuel"],row["health"]])), path)
            replay = Replay(row)
            actions = bytes(map(int, archive["actions"]))
            check(sha(actions) == archive["actions_sha256"], path)
            for act in actions:
                replay.advance(act)
            check(replay.status != "RUNNING" and all(archive[k] == v for k,v in replay.outcome().items()), path)
            count += int(replay.status == "SUCCESS")
            items.append(archive)
        wins[split] = count
    expected = json.loads((baseline/"summary.json").read_bytes())
    check(sha(encode(items)) == expected["episodes_sha256"], "Хеш исходных траекторий")
    check(wins == {"dev":81,"I":79,"II":81,"III":74}, wins)
    return dict(weight_sha256=actual_hash, episodes_sha256=sha(encode(items)), wins=wins,
                replayed_steps=sum(len(r["actions"]) for r in items), episodes=len(items))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"bank-audit.json")
    args = parser.parse_args()
    cases, inventory = load_banks()
    result = dict(banks=inventory, historical=archived_baseline(cases), hand_checks=physical_sanity(),
                  geometry="wall-only, canonical minimum over eight rotations/reflections")
    save(args.output, result)
    print(json.dumps(result["historical"]))
