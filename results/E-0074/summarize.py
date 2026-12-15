"""Обработка первичных поездок E74 без вызова симулятора."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import math

HERE = Path(__file__).resolve().parent
G05_ROWS = HERE.parent/"E-0021/conditional/runs/G05-u12-dev.jsonl"
FIELDS = ["moves","success","status","steps","refuels","repairs"]


def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]


def read(tag):
    return rows(HERE/(tag+".jsonl"))


def pairs(first, second):
    old = {r["name"]:r for r in first}
    assert set(old) == {r["name"] for r in second} and len(second) == 100
    wins,losses = [],[]
    changes = {k:0 for k in FIELDS}
    first_divergence = []
    for r in second:
        before = old[r["name"]]
        for k in FIELDS:
            changes[k] += before[k] != r[k]
        if before["moves"] != r["moves"]:
            turn = next((i for i,(a,b) in enumerate(zip(before["moves"],r["moves"])) if a != b),
                        min(before["steps"],r["steps"]))
            first_divergence.append([r["name"], turn+1])
        if r["success"] > before["success"]:
            wins.append(r["name"])
        elif r["success"] < before["success"]:
            losses.append(r["name"])
    n = len(wins)+len(losses)
    # Двусторонний точный знаковый тест для несогласующихся пар, описательно.
    p = min(1., 2 * sum(math.comb(n,i) for i in range(min(len(wins),len(losses))+1))/2**n)
    return dict(gained=wins,lost=losses, changed=changes, first_divergent_step=first_divergence,
                descriptive_exact_p=p)


def main():
    cache = {p.stem:rows(p) for pattern in ("D01-*.jsonl","D02-*.jsonl") for p in HERE.glob(pattern)}
    assert hashlib.sha256(G05_ROWS.read_bytes()).hexdigest() == "ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
    cache["G05"] = rows(G05_ROWS)
    comparable = [("D01-hi","D01-pre-H"), ("D01-pre-H","D01-H-cycle"), ("G05","D01-H-cycle"),
                  ("D01-pre-P","D01-P-cycle"), ("D01-pre-C","D01-C-cycle"),
                  ("D01-C-cycle","D01-P-cycle"), ("D02-Cgoal","D01-P-cycle"),
                  ("D01-C-cycle","D01-C-independent"),("D01-P-cycle","D01-P-independent"),
                  ("D01-H-cycle","D01-H-independent"),("D01-H-cycle","D01-own-independent"),
                  ("D02-pre-independent-P","D02-after-independent-P"),
                  ("D02-pre-independent-H","D01-own-independent"),("D01-P-cycle","D01-H-cycle"),
                  ("D01-H-cycle","D02-H-no-turn")]
    comparisons = {f"{a} -> {b}":pairs(cache[a],cache[b]) for a,b in comparable}
    summary = {}
    for tag,data in cache.items():
        assert len(data) == len({r["name"] for r in data}) == 100
        assert all(r["steps"] == len(r["moves"]) for r in data)
        summary[tag] = dict(success=sum(r["success"] for r in data),
            status=Counter(r["status"] for r in data),
            by_family={f:sum(r["success"] for r in data if r["family"]==f) for f in sorted({r["family"] for r in data})},
            totals={k:sum(r[k] for r in data) for k in ("steps","repairs","refuels","closed_steps","closed_ports",
                    "switches","changed_driver","changed_rule_same_view","junctions") if k in data[0]})
    physical = {}
    for rule in ("cycle","independent"):
        data = read("R01-"+rule+"-episodes")
        updates = read("R01-"+rule+"-updates")
        assert len(data)==128 and len(updates)==8
        physical[rule] = dict(episodes=128,steps=sum(r["steps"] for r in data),
             status=Counter(r["status"] for r in data),final_l2=updates[-1]["total_l2"],
             reward_asymmetric_pairs=sum(x!=y for u in updates for x,y in u["rewards"]),
             maps=len({r["name"] for r in data}),mean_reward=sum(r["reward"] for r in data)/128)
    teachers = read("T01-witnesses")
    data = dict(dev=summary,pairs=comparisons,rl=physical,
        witnesses=dict(episodes=len(teachers),excluded=sum(r["omitted_reverse"] for r in teachers),
                       steps=sum(len(r["moves"]) for r in teachers)), hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(HERE.glob("*.jsonl"))})
    with (HERE/"analysis.json").open("x", encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
    for k,v in comparisons.items():
        print(k, len(v["gained"]),len(v["lost"]),v["changed"]["moves"])

if __name__ == "__main__":
    main()

