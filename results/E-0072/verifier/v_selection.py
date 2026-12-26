"""Recount the A02 selection from all six primary tapes and compare named finishes."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "runs"


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def panel(path):
    data = rows(path)
    names = {r["name"] for r in data}
    assert len(names) == len(data) == 100
    assert all(r["steps"] == len(r["moves"]) and r["success"] == (r["status"] == "SUCCESS") for r in data)
    wins = [r for r in data if r["success"]]
    return names, {r["name"] for r in wins}, sum(r["steps"] for r in wins)


def read_selection():
    names, original, _ = panel(RUN / "A00/zero.jsonl")
    budget = json.loads((RUN / "A01-budget/result.json").read_bytes())["updates"]
    winners = {}
    summary = {}
    for arm in ("A", "S"):
        folder = RUN / f"A02-{arm}"
        ranks = []
        successes = {}
        scores = rows(folder / "scores.jsonl")
        for u, score in zip((budget // 4, budget // 2, budget), scores, strict=True):
            tag = f"rl-{u:03}"
            found, finished, length = panel(folder / f"{tag}.jsonl")
            assert names == found
            assert (tag, len(finished), length) == (score["tag"], score["score"], score["success_steps"])
            ranks.append((-len(finished), length, u))
            successes[u] = finished
        negative, length, u = min(ranks)
        claim = json.loads((folder / "selection.json").read_bytes())
        digest = sha256((folder / "frozen.pt").read_bytes()).hexdigest()
        assert sha256((RUN / f"A01t-{arm}/rl-{u:03}.pt").read_bytes()).hexdigest() == digest
        assert (u, -negative, digest) == (claim["update"], claim["score"], claim["sha"])
        winners[arm] = successes[u]
        summary[arm] = dict(update=u, score=-negative, success_steps=length, weights_sha=digest,
                            candidates=[dict(update=i, score=-s, success_steps=n) for s,n,i in ranks])
    summary["A_vs"] = {key:dict(gained=sorted(winners["A"] - base), lost=sorted(base - winners["A"]))
                       for key, base in (("S", winners["S"]), ("A00", original))}
    return summary


if __name__ == "__main__":
    result = read_selection()
    with (HERE / "V72-A03-1-selection.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result))
