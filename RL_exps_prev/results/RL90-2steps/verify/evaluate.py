"""Проверка RL90. Регистрация исходников и весов предшествует вызову final."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import importlib
import json
import math
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

from audit import BANKS, DIPLOM, DIRS, HERE, Replay, check, encode, load_banks, save, sha

sys.path.insert(0, str(DIPLOM))
from maze.environment import Environment, Status
from maze.interface import Move, Observation
from maze.levels import Level

MOVES = tuple(Move)
check(tuple(m.value for m in MOVES) == DIRS, "Порядок восьми движений")
STEP_FIELDS = ["step","x","y","fuel","health","dF","dR","memory_sha256","window","scores",
               "action","moved","next_x","next_y","next_fuel","next_health","outcome"]
PHYSICS = ["maze/"+s+".py" for s in ("environment","memory","interface","grid","levels")]
PROTOCOL = {"health_period":2, "threshold_per_original_bank":90, "tries":1, "move_order":[m.name for m in MOVES]}


def resolve(spec, path):
    return (spec.parent / path).resolve()


def validate_seal(spec):
    manifest = json.loads(spec.read_bytes())
    check(manifest["entry"] and manifest["weights"] in manifest["files"], "Отсутствуют точка входа или регистрация весов")
    for path, expected in manifest["files"].items():
        actual = sha(resolve(spec, path).read_bytes())
        check(actual == expected, (path, expected, actual))
    check(all(resolve(spec, p).is_dir() for p in manifest["pythonpath"]), "pythonpath")
    return manifest


def setup(spec):
    global loader, weights
    manifest = validate_seal(spec)
    sys.path[:0] = [str(resolve(spec, p)) for p in manifest["pythonpath"]]
    import torch
    torch.set_num_threads(1)
    module = importlib.import_module(manifest["entry"])
    recorded = {resolve(spec, k) for k in manifest["files"]}
    check(Path(module.__file__).resolve() in recorded, "Модуль загрузчика вне регистрации")
    loader = module.load
    weights = resolve(spec, manifest["weights"]).read_bytes()


def decide(controller, view):
    check(type(view) is Observation, "Вход отличается от Observation")
    if hasattr(controller, "scores"):
        raw = controller.scores(view)
        chosen = None
    else:
        chosen = MOVES.index(controller.choose(view))
        raw = controller.last_scores
    scores = [float(x) for x in raw]
    check(len(scores) == 8 and any(math.isfinite(x) for x in scores) and
          all(math.isfinite(x) or x == -math.inf for x in scores), "Ожидаются восемь оценок")
    a = max(range(8), key=scores.__getitem__)
    check(chosen is None or chosen == a, "Решение расходится с оценками восьми действий")
    return a, [None if x == -math.inf else x for x in scores]


def marker(controller, expected):
    if hasattr(controller, "previous"):
        check(tuple(controller.previous) == expected, "Регистры предыдущих фактических расстояний")


def memory_hash(memory):
    return sha("\n".join(memory).encode("ascii"))


class Witness:
    """Стартовая память восстанавливается из координат F/R, следующие снимки из окон."""
    def __init__(self, row):
        self.sim = Replay(row, instruments=True)
        self.memory = [bytearray(ord(c) if c in "FR" else 63 for c in line) for line in row["grid"]]
        self.digest = None
        self.first_both_windows = None
        self.service_cells = {s:self.sim.find(s) for s in "FR"}

    def sense(self):
        r = self.sim
        x,y = r.xy
        changed = self.digest is None
        window = []
        for yy in range(y-1,y+2):
            line = []
            for xx in range(x-1,x+2):
                c = r.grid[yy][xx] if 0 <= xx < r.w and 0 <= yy < r.h else "#"
                if c == "A":
                    c = "."
                if 0 <= xx < r.w and 0 <= yy < r.h and self.memory[yy][xx] != ord(c):
                    self.memory[yy][xx] = ord(c)
                    changed = True
                line.append(c)
            window.append("".join(line))
        if changed:
            self.digest = sha(b"\n".join(self.memory))
            if self.first_both_windows is None and all(any(
                0 < xx < r.w-1 and 0 < yy < r.h-1 and
                all(63 not in line[xx-1:xx+2] for line in self.memory[yy-1:yy+2])
                for xx,yy in locs) for locs in self.service_cells.values()):
                self.first_both_windows = r.steps
        return [r.steps+1, x,y,r.f,r.hlt,r.distances["F"].get(r.xy),r.distances["R"].get(r.xy),
                self.digest,window]


def labels(w):
    r = w.sim
    return dict(first_refuel=r.first.get("F"), first_repair=r.first.get("R"), first_both_windows=w.first_both_windows,
                unique_positions=len(r.positions), stage=("after_both_windows" if w.first_both_windows is not None
                else "before_both_windows"))


def check_trace(row, path):
    with gzip.open(path, "rb") as f:
        header = json.loads(next(f))
        check(header["geometry"] == row["geometry"] and header["id"] == row["name"] and
              header["initial"] == [row["fuel"],row["health"]] and header["fields"] == STEP_FIELDS,
              f"Некорректное начало {path}")
        witness = Witness(row)
        sim = witness.sim
        actions = bytearray()
        for data in f:
            record = json.loads(data)
            if isinstance(record, dict):
                check(record["final"] == sim.outcome() and sim.status != "RUNNING", path)
                witness.sense()
                check(record["labels"] == labels(witness) and record["actions_sha256"] == sha(actions), path)
                check(not f.read(1), path)
                return {**header, **record}
            pre = witness.sense()
            check(record[:9] == pre, (row["name"],sim.steps,"наблюдение"))
            scores, action = record[9:11]
            check(len(scores) == 8 and any(isinstance(n,(int,float)) for n in scores)
                  and all(n is None or math.isfinite(n) for n in scores), path)
            check(action == max(range(8),key=lambda a: -math.inf if scores[a] is None else scores[a]), path)
            moved = sim.advance(action)
            actions.append(action)
            check(record[11:] == [moved,*sim.xy,sim.f,sim.hlt,sim.status], (row["name"],sim.steps,"переход"))
    raise ValueError(f"Нет терминальной записи {path}")


def drive(job):
    row, split, output, seal_hash = job
    target = output/split/(row["name"]+".jsonl.gz")
    if target.exists():
        result = check_trace(row, target)
        check(result["seal_sha256"] == seal_hash and result["split"] == split, target)
        return result
    level = Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))
    env = Environment(level, health_period=2)
    controller = loader(weights)
    marker(controller, (None,None))
    header = dict(id=row["name"],split=split,tier=row["tier"],geometry=row["geometry"],seal_sha256=seal_hash,
                  initial=[row["fuel"],row["health"]],fields=STEP_FIELDS)
    actions = bytearray()
    previous = (None,None)
    previous_move = previous_moved = None
    # One-entry cache for identical type memory in successive observations.
    fingerprint = lru_cache(maxsize=1)(memory_hash)
    temp = target.with_suffix(".partial")
    with temp.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, filename="", mode="wb", compresslevel=2, mtime=0) as zipped:
            def line(data):
                zipped.write(encode(data)+b"\n")
            line(header)
            witness = Witness(row)
            while env.status is Status.RUNNING:
                v = env.view
                marker(controller, previous)
                check((v.dx, v.dy) == (level.goal[0]-v.position[0],level.goal[1]-v.position[1])
                      and (v.last_move, v.moved) == (previous_move,previous_moved), "Поле Observation")
                index, scores = decide(controller, v)
                previous = v.fuel_distance,v.repair_distance
                marker(controller, previous)
                prefix = [env.steps+1,*v.position,v.fuel,v.health,*previous,fingerprint(v.memory),list(v.window)]
                check(prefix == witness.sense(), (row["name"],env.steps,"показания"))
                env.step(MOVES[index])
                previous_move = MOVES[index]
                previous_moved = witness.sim.advance(index)
                actions.append(index)
                line([*prefix,scores,index,env.moved,*env.position,env.fuel,env.health,env.status.name])
            final = dict(outcome=env.status.name,steps=env.steps,refuels=env.refuels,repairs=env.repairs,
                         final_position=list(env.position),final=[env.fuel,env.health])
            witness.sense()
            line(dict(final=final,labels=labels(witness),actions_sha256=sha(actions)))
    validated = check_trace(row,temp)
    temp.rename(target)
    return validated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["final","replay"])
    parser.add_argument("--seal", required=True, type=Path)
    parser.add_argument("--seal-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    spec = args.seal.resolve()
    check(sha(spec.read_bytes()) == args.seal_sha256, "Хеш регистрации")
    manifest = validate_seal(spec)
    rows, inventory = load_banks([(resolve(spec, p),h) for p,h in manifest.get("extra_train",{}).items()])
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    for split in BANKS:
        (output/split).mkdir(exist_ok=True)
    settings = dict(protocol=PROTOCOL,seal_sha256=args.seal_sha256,geometry_audit=inventory,
                    evaluator={f:sha((HERE/f).read_bytes()) for f in ("evaluate.py","audit.py")},
                    physics={f:sha((DIPLOM/f).read_bytes()) for f in PHYSICS})
    save(output/"conditions.json", settings)
    jobs = [(row,split,output,args.seal_sha256) for split,batch in rows.items() for row in batch]
    if args.mode == "final":
        with ProcessPoolExecutor(max_workers=args.workers, initializer=setup,initargs=(spec,)) as pool:
            results=[]
            for result in pool.map(drive,jobs):
                results.append(result)
                if len(results)%25 == 0:
                    print(f"{len(results)}/{len(jobs)}",flush=True)
    else:
        results = [check_trace(row,output/split/(row["name"]+".jsonl.gz")) for row,split,_,_ in jobs]
    summary = {}
    for split in BANKS:
        batch = [r for r in results if r["split"] == split]
        check(len(batch) == 100 and all(r["seal_sha256"] == args.seal_sha256 for r in batch), split)
        counts = Counter(r["final"]["outcome"] for r in batch)
        summary[split] = dict(total=100,success=counts["SUCCESS"],outcomes=dict(counts),
                              steps=sum(r["final"]["steps"] for r in batch))
    stripped = [{k:v for k,v in result.items() if k!="fields"} for result in results]
    save(output/"episodes.json",stripped)
    save(output/"summary.json",dict(banks=summary, pass_all=all(summary[s]["success"]>=90 for s in ("I","II","III")),
                                    episodes_sha256=sha(encode(stripped)), seal_sha256=args.seal_sha256))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
