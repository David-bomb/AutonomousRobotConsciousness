"""Подвести парные итоги C00–C03 из сохранённых траекторий."""
from collections import Counter
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUT = HERE / "runs"


def read(name):
    return [json.loads(row) for row in (OUT / name).read_text(encoding="utf-8").splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    selected = json.loads((OUT / "selected.json").read_text(encoding="utf-8"))
    tags = ["C00", "C01", "C02-08", "C02-16", "C02-24", "C03"]
    maps = {}
    for tag in tags:
        rows = read(tag + "-dev.jsonl")
        indexed = {r["name"]: r for r in rows}
        assert len(rows) == len(indexed) == 100
        assert all(r["steps"] == len(r["moves"]) and set(r["moves"]) <= set("01234567")
                   and r["success"] == int(r["status"] == "SUCCESS") for r in rows)
        if maps:
            assert list(indexed) == list(maps["C00"])
        maps[tag] = indexed
    teacher = read("C01-teacher.jsonl")
    rl = read("C02-train.jsonl")
    updates = read("C02-updates.jsonl")
    assert len(teacher) == 500 and len(rl) == 24*12 and len(updates) == 24
    assert all(r["steps"] == len(r["moves"]) for r in teacher+rl)
    assert all(r["steps"] == len(r["rewards"]) for r in rl)
    assert digest(OUT / "frozen.pt") == selected["weights_sha256"]
    assert digest(HERE / "policy_impl.py") == selected["policy_sha256"]
    pairs = {}
    for a, b in [("C00", "C01"), ("C01", selected["tag"]), ("C03", selected["tag"])]:
        wins, losses, families = [], [], {}
        for name, old in maps[a].items():
            new = maps[b][name]
            assert old["family"] == new["family"]
            f = new["family"]
            families.setdefault(f, [0, 0])
            if new["success"] > old["success"]:
                wins.append(name)
                families[f][0] += 1
            elif new["success"] < old["success"]:
                losses.append(name)
                families[f][1] += 1
        pairs[f"{a} -> {b}"] = dict(delta=len(wins)-len(losses), gained=wins, lost=losses,
                                      gained_lost_per_family=families)
    report = dict(dev={tag:json.loads((OUT / (tag+"-score.json")).read_text(encoding="utf-8"))
                       for tag in tags}, selected=selected, pairs=pairs,
                  teacher_status=dict(Counter(r["status"] for r in teacher)),
                  rl_status=dict(Counter(r["status"] for r in rl)), first_update=updates[0],
                  min_reward_grad=min(r["reward_only_head_grad_l2"] for r in updates),
                  max_cuda_allocated_bytes=max(r["peak_bytes"] for r in updates),
                  raw_sha256={p.name:digest(p) for p in sorted(OUT.glob("*.jsonl"))},
                  code_sha256={p.name:digest(p) for p in sorted(HERE.glob("*.py"))})
    (OUT / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(json.dumps({tag: data["success"] for tag, data in report["dev"].items()}))
    print(json.dumps({key: [len(v["gained"]), len(v["lost"])] for key, v in pairs.items()}))


if __name__ == "__main__":
    main()
