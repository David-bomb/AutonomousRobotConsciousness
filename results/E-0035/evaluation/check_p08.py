"""Сверка уже записанных P08 и P06. Симулятор и актор не импортируются."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


EVAL = Path(__file__).resolve().parent
BRANCH = EVAL.parent
ROOT = BRANCH.parents[1]
OUT = EVAL / "P08"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main():
    manifest_path = BRANCH / "handoff-manifest.json"
    assert digest(manifest_path) == "ac57264abdefd98a81837d8de12c20537028376cfa6037ac7ce071ce8947d872"
    m = json.loads(manifest_path.read_bytes())
    assert all(digest(ROOT / path) == h for path, h in m["code_and_data"].items())
    weights = digest(BRANCH / m["weights"])
    assert weights == "f86ad5e5669a807c100a222d80aa0cb8e5ea44ac8145c565e9c8c2e716ba088a"
    traces = OUT / "dev.jsonl"
    ref = BRANCH / m["dev_reference"]
    cases = rows(ROOT / "results/E-0018/data/dev.jsonl")
    got, original = rows(traces), rows(ref)
    assert len(set(r["name"] for r in cases)) == len(cases) == len(got) == len(original) == 100
    fields = ("name","family","moves","status","success","steps","refuels","repairs")
    matches = Counter()
    families = Counter({c["family"]: 0 for c in cases})
    statuses = Counter()
    disagreements = []
    for case, actual, expected in zip(cases, got, original, strict=True):
        assert actual["name"] == case["name"] and actual["family"] == case["family"]
        assert actual["success"] == int(actual["status"] == "SUCCESS")
        assert len(actual["moves"]) == actual["steps"] and set(actual["moves"]) <= set("01234567")
        different = []
        for key in fields:
            matches[key] += actual[key] == expected[key]
            if actual[key] != expected[key]:
                different.append(key)
        if different:
            disagreements.append({"name":actual["name"],"fields":different})
        families[case["family"]] += actual["success"]
        statuses[actual["status"]] += 1
    report = dict(phase="P08", reference_phase="P06", n=100, success=sum(families.values()),
                  by_family=families, terminal=statuses, commands=sum(r["steps"] for r in got),
                  matches=matches, differences=disagreements, exact=not disagreements,
                  weights_sha256=weights, traces_sha256=digest(traces), reference_sha256=digest(ref),
                  manifest_sha256=digest(manifest_path), check_sha256=digest(Path(__file__)))
    with (OUT / "result.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report,f,indent=2,ensure_ascii=False)
        f.write("\n")
    print(json.dumps(report,ensure_ascii=False))


if __name__ == "__main__":
    main()
