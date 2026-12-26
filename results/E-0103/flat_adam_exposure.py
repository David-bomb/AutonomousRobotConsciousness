"""Подсчитать реальные шаги Adam в группах с точно нулевым градиентом для шести потерь."""
from collections import Counter
from pathlib import Path
import json

from protocol import HERE, METHODS, SEED, SHORT, course, digest, read

OUT = HERE/"flat-adam-exposure"


def audit(folder):
    s = read(folder/"summary.json")
    costs = Counter()
    old = run = longest = 0
    with (folder.parent/"groups.jsonl").open(encoding="utf-8") as file:
        for line in file:
            g = json.loads(line)
            d = g["updates"]-old
            assert d>=0 and g["max_grad"]>=0
            old = g["updates"]
            no_grad = d>0 and g["max_grad"]==0
            if no_grad:
                run += d
                longest = max(longest,run)
            elif d:
                run = 0
            costs.update(groups=1,updates=d,complete_zero_batches=d*no_grad,zero_grad_groups=no_grad,
                         empty_groups=g["wins"]==0,zero_on_empty=d*(no_grad and g["wins"]==0),
                         zero_on_won=d*(no_grad and g["wins"]>0),rejected=not g["accepted"])
            if g["group"]==s["groups"]:
                break
    assert costs["groups"]==s["groups"] and costs["updates"]==s["updates"]
    return dict(**costs,longest_consecutive_flat_steps=longest,
                lower_bound_fraction=costs["complete_zero_batches"]/max(1,costs["updates"]),
                dev=s["dev"],steps=s["commands"],weights=s["weights"])


def main():
    families = read(HERE/"leader-family/complete.json")["outcomes"]
    dirs = {}
    for g in (16,32):
        for m in METHODS:
            for o in ("scratch","grpo","sarsa"):
                name=f"{m}-g{g}-{o}-s{SEED}"
                dirs[name]=HERE/"runs"/name/str(SHORT)
            name=f"{m}-g{g}-family28-s{SEED}-leader-native-frontier"
            folder=HERE/"runs"/name/str(SHORT)
            assert any(r["weights"]==read(folder/"summary.json")["weights"] for r in families)
            dirs[name]=folder
    for name in ("grpo-g4-own-achieved-more-s95002-achieved-elite-transfer",
                 "grpo-g4-goal-count-all-extra-s95002-elite-transfer"):
        dirs[name]=HERE/"runs"/name/str(SHORT)
    spec=dict(driver=digest(Path(__file__)),rows={k:digest(f/"summary.json") for k,f in dirs.items()},
              optimizer=digest(HERE/"objectives.py"),pooled=digest(HERE/"pooled_groups.py"),
              design="For 36 original one-start G16/G32 cells, 12 matched cells from family28, and two pooled G4 references, "
              "use the sealed first 65536-command group-tape prefix. An entire optimizer block with max_grad==0 and a strictly "
              "positive difference in cumulative Adam calls is observed exactly flat. Count its updates, zero-success episodes, "
              "longest consecutive flat-update span and distinct groups. A nonzero max hides possibly flat minibatches within "
              "mixed blocks, so report a lower bound. Rejected groups without an update count zero. No claim about actual parameter "
              "motion from aggregate norms alone. Consider a matched optimizer variant only for methods with at least 15% flat "
              "updates on warmed-up family28 at one of the larger group sizes, after the common family34 comparison is available.")
    course.register(OUT/"registration.json",spec)
    measured={k:audit(f) for k,f in dirs.items()}
    warm={k:r for k,r in measured.items() if "family28" in k}
    eligible={k:r["lower_bound_fraction"] for k,r in warm.items() if r["lower_bound_fraction"]>=.15}
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),points=measured,eligible=eligible))
    print("Flat Adam exposure on family28",[(k.split("-")[:2],r["complete_zero_batches"],r["updates"],
        round(r["lower_bound_fraction"],3),r["longest_consecutive_flat_steps"]) for k,r in warm.items()],flush=True)


if __name__=="__main__":
    main()
