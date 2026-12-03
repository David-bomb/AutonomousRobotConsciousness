"""Однократная проверка выбранного junction-spare на существующей сотне dev E-0016."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

from trials import HERE, cases, measure
from maze.datasets import geometry
from maze.levels import Level


def evaluate(row):
    level = Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))
    case = "dev", row["name"], row["tier"], row["family"], level
    [(name, episode)] = measure(["junction-spare"], case)
    assert name == "junction-spare"
    return episode


def main():
    bank = HERE / "dev-bank"
    raw = (bank / "dev.jsonl").read_bytes()
    digest = sha256(raw).hexdigest()
    assert digest == json.loads((bank / "manifest.json").read_bytes())["splits"]["dev"]["sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    geometries = {geometry(row["grid"]) for row in rows}
    assert len(geometries) == len(rows) == 100
    assert all(geometry(row["grid"]) == row["geometry"] for row in rows)
    assert not geometries.intersection(geometry(level.grid) for *_, level in cases())
    with ProcessPoolExecutor(5) as pool:
        episodes = list(pool.map(evaluate, rows))
    wins = Counter(r["tier"] for r in episodes if r["status"] == "SUCCESS")
    report = dict(agent="junction-spare", bank_sha256=digest, wins=sum(wins.values()),
                  by_tier=wins, episodes=episodes)
    (HERE / "junction-spare-dev.json").write_text(json.dumps(report, ensure_ascii=False)+"\n",
                                                  encoding="utf8")
    print(f'{report["wins"]}/100', dict(wins))


if __name__ == "__main__":
    main()
