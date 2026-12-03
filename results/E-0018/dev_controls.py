"""Контроли на новых dev-картах. Не участвуют в выборе финального кандидата."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run import INITIAL, counts, evaluate, load_bank, np, save


def paired(before, after):
    a = {r["name"]: bool(r["success"]) for r in before}
    b = {r["name"]: bool(r["success"]) for r in after}
    if a.keys() != b.keys():
        raise ValueError("Разные карты")
    return dict(Counter(("both" if a[k] and b[k] else "lost" if a[k] else
                         "gained" if b[k] else "neither") for k in a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads((args.fit / "frozen.json").read_bytes())
    base = json.loads((args.fit / "initial-dev.json").read_bytes())
    fitted = json.loads((args.fit / f'dev-{frozen["epoch"]:02}.json').read_bytes())
    only_goal = np.zeros_like(INITIAL)
    only_goal[:, 0] = -1.e6
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = evaluate(pool, load_bank(args.data / "dev.jsonl"), only_goal)
    save(args.out, dict(goal_only=counts(rows), initial=counts(base), trained=counts(fitted),
                        goal_to_initial=paired(rows, base), initial_to_fit=paired(base, fitted), rows=rows))
