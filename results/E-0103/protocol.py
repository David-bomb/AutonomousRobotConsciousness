"""Разрешённые источники E-0103 и воспроизводимая очередь учебных стартов."""
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Many archived CLI programs rely on assertions for physical replay and data validation.
# Reject optimized execution before a driver can produce a partial or unchecked artifact.
if not __debug__ and Path(sys.argv[0]).resolve().parent == HERE:
    raise RuntimeError("Run E-0103 experiment scripts without -O or PYTHONOPTIMIZE")
E102 = HERE.parent / "E-0102"
sys.path.insert(0, str(E102))
from paired_curriculum import CFG, course, curriculum, expected_registration, source_hashes
from common import DEV, append, digest, read, save

METHODS = ("grpo", "llds", "sapo", "gspo", "dcpo", "dapo")
ORIGINS = ("scratch", "grpo", "sarsa")
SEED = 95002
SHORT = 65536
LONG = 262144
DONORS = {"grpo": E102 / "scratch/b12/weights.pt", "sarsa": course.START / "weights.pt"}


def identity(row):
    payload = [row["grid"], row["fuel"], row["health"]]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def prepare():
    sources = source_hashes()
    if sources != expected_registration()["sources"]:
        raise ValueError("Historical training inputs changed")
    blocks, archived = curriculum()
    if archived != expected_registration()["archived_blocks"]:
        raise ValueError("Historical course changed")
    from audit_splits import shape
    excluded = {shape(r["grid"]) for r in course.bank("stage") + course.assess_rows("dev")}
    pools = {str(i): {} for i in range(1, 7)}
    pools["short"] = {}
    rejected = {}
    for _, _, (current, review, short) in blocks:
        for rows, is_short in ((current + review, False), (short, True)):
            for row in rows:
                assert "train" in row["name"]
                key = identity(row)
                bucket = pools["short" if is_short else str(row.get("stage", 1))]
                if key in bucket or key in rejected:
                    continue
                if shape(row["grid"]) in excluded:
                    rejected[key] = "stage/dev geometry"
                    continue
                # Native feasible length, including stocks; discard invalid inherited starts.
                ride = course.CourseRide(row)
                if ride.shortest is None:
                    rejected[key] = "unreachable with initial stocks"
                    continue
                bucket[key] = dict(row, task_id=key, feasible_length=ride.shortest)
    course.register(HERE / "train-pools.json", {k:list(v.values()) for k,v in pools.items()})
    # This bank was frozen before the E-0098/99 replay repair. Check the current
    # code above, then compare the old provenance and regenerated data separately.
    stored = HERE / "data-check.json"
    if stored.exists():
        if digest(stored) != read(HERE/"registration.json")["source_data"]:
            raise ValueError("Original data manifest changed")
        sources = expected_registration(before_sarsa_repair=True)["sources"]
    course.register(stored, dict(counts={k:len(v) for k,v in pools.items()}, rejected=rejected,
                    dev=digest(DEV), archived=archived, sources=sources))
    assert all(pools.values())
    queue = [dict(method=m, group=g, origin=o, seed=SEED, budget=SHORT, status="planned")
             for g in (16,32,4) for m in (METHODS if g !=4 else ("grpo",)) for o in ORIGINS]
    course.register(HERE / "queue.json", queue)
    course.register(HERE / "registration.json", dict(date="2026-12-11", target="50/100 greedy dev E-0018",
        rule="check after each frozen budget, replay first qualifying policy and stop", stage="E-0095 all 100",
        donors={k:digest(v) for k,v in DONORS.items()}, seeds=[SEED,SEED+1],
        source_data=digest(HERE/"data-check.json"), train=digest(HERE/"train-pools.json"),
        short=SHORT, long=LONG, queue=digest(HERE/"queue.json"), reward=course.previous.NAME,
        cfg=CFG, temperature=.25, epochs=2, clipping_grad=1, reference_kl=0,
        course="cycle stages 1,2,3,4,5,6,short,6,short,retry. Retry uniform among failed starts; otherwise short. Independent shuffled decks.",
        selection="per origin among five new methods: dev wins, stage qualified, lower dev bump rate. Matched GRPO; shared winner also runner up. Continue then repeat on seed 95003.",
        training_device="cuda", official_evaluation=False))
    print({k:len(v) for k,v in pools.items()}, "excluded",len(rejected),flush=True)


class Schedule:
    cycle = ("1","2","3","4","5","6","short","6","short","retry")

    def __init__(self, pools, seed):
        self.keys = {k:[r["task_id"] for r in v] for k,v in pools.items()}
        self.draws = {}
        self.rng = {k:random.Random(f"{seed}/{k}") for k in (*self.keys,"retry")}
        self.weak = set()
        self.i = 0

    def next(self):
        kind = self.cycle[self.i % len(self.cycle)]
        self.i += 1
        if kind == "retry":
            if self.weak:
                key = self.rng[kind].choice(sorted(self.weak))
                self.weak.remove(key)
                return key, kind
            kind = "short"
        if not self.draws.get(kind):
            self.draws[kind] = self.rng[kind].sample(self.keys[kind], len(self.keys[kind]))
        return self.draws[kind].pop(), kind


if __name__ == "__main__":
    prepare()
