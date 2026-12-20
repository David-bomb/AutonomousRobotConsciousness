"""Сопоставимое обучение трёх сетей фазы 176 на одних и тех же стартах."""
from pathlib import Path
import random
import sys
from unittest.mock import patch
import torch

from protocol import HERE, SEED, read, course, digest
from frontier_data import FOLDER
from service_post176 import TRIAL, PARENTS, source
from service_post48 import rows_of, SOURCE, TRIAL as BASE
import service_grouprecall49 as shared

OUT = HERE/"recall176"
PREVIOUS = "creditrecall49"


def selection():
    _,rows,before,_ = rows_of(0)
    train = {r["task_id"] for r in rows}
    assert len(train) == 960
    selected = {}
    for key,path in PARENTS.items():
        rec = read(path/"dev-native-cpu-replay.json")
        assert rec["dev"]==49 and rec["all_records_equal"] and rec["weights"]==digest(path/"weights.pt")
        native,tapes = source(key)
        assert [r["task_id"] for r in rows] == [r["task_id"] for r in native]
        table = {"old":[], "both":[]}
        for row,t,u in zip(rows,before,tapes,strict=True):
            assert row["name"]==t["name"]==u["name"] and "train" in row["name"]
            if t["success"]:
                table["both" if u["success"] else "old"].append(row["task_id"])
        assert len(table["old"])==10 and len(set(table["both"]))==len(table["both"])==363
        assert set(table["old"]).isdisjoint(table["both"])
        selected[key]=table
    assert all(v==selected["eachnativefull"] for v in selected.values())
    return selected


def orders(seed,records):
    pool = records["eachnativefull"]
    rng = {k:random.Random(f"E103-wakeonline48/{seed}/"+("loss" if k=="old" else "win")) for k in pool}
    draw = {k:[] for k in pool}
    order = []
    for i in range(max(shared.STEPS)):
        k = "old" if i%2==0 else "both"
        if not draw[k]:
            draw[k] = rng[k].sample(pool[k],len(pool[k]))
        order.append([draw[k].pop(),k])
    assert len(set(t for t,k in order if k=="old"))==10
    assert len(set(t for t,k in order if k=="both"))==16
    assert len(set(t for t,k in order[:16]))==16
    assert all(task in records[name][k] for task,k in order for name in PARENTS)
    return {name:order for name in PARENTS}


def register():
    spec = dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,seeds=shared.SEEDS,
        weights={k:digest(f/"weights.pt") for k,f in PARENTS.items()},reference=digest(SOURCE/"weights.pt"),
        selection=digest(OUT/"selection.json"),orders=digest(OUT/"orders.json"),train=digest(FOLDER/"train.json"),
        basis=digest(OUT/"basis.pt"),records=[digest(d/"result.json") for d in (TRIAL,BASE)],
        code={f:digest(HERE/f) for f in ("service_grouprecall49.py","service_countpool49.py","service_post176.py",
            "service_sequence176.py","service_post49.py","service_post48.py","service_wakeonline48.py",
            "service_wake48.py","service_window_training.py","night.py","objectives.py","pooled_groups.py","family_report.py")},
        method="grpo",temperature=shared.T,groups=shared.GROUPS,starts=16,planned_groups=shared.STEPS,
        lr=.003,columns=shared.COLUMNS,epochs=2,
        design="Three post-GRPO 49 networks from 176 lost exactly the same ten of the 373 training wins of 144. "
        "Alternate a lost and a retained start from identical sets and identical order for all three and G4/16/32. "
        "16 distinct tasks in the first block, 26 distinct of 32 in total. Compare after 32 and 64 updates of 56 weights. "
        "One frozen actor per 16 groups, group-relative advantages, two seeds. Physical commands recorded per branch. "
        "As in 197, the grouprecall49 prefix identifies the optimizer, the course and actor names distinguish this phase. "
        "Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


if __name__=="__main__":
    with patch.multiple(shared,OUT=OUT,WEIGHTS=PARENTS,selection=selection,plan=orders,register=register):
        if sys.argv[1:]==["--check"]:
            shared.check()
        elif not sys.argv[1:]:
            assert (HERE/PREVIOUS/"complete.json").exists()
            shared.main()
        else:
            raise SystemExit("Use --check or no arguments")
