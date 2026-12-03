"""Run the frozen fuelreturn function once per physical step on held-out training blocks."""
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fuelreturn"))
from fuel_policy import load
from runtime import ROOT, MOVES, Status, env_for


def main():
    plan = json.loads((HERE / "wave4-plan.json").read_bytes())
    for name, key in [("weights.json", "weights_sha256"), ("freeze.json", "freeze_sha256")]:
        assert sha256((HERE / "fuelreturn" / name).read_bytes()).hexdigest() == plan[key]
    controller = load()
    directory = HERE / "wave4-training"
    directory.mkdir(exist_ok=True)
    for split, start in [("C", 9200), ("D", 9300)]:
        source = ROOT / "results/E-0016/sequence/spatial/large.jsonl"
        with source.open(encoding="utf8") as stream:
            rows = [json.loads(line) for line in islice(stream, start, start + 100)]
        path = directory / (split + ".jsonl")
        previous = [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []
        completed = {r["geometry"] for r in previous}
        assert len(completed) == len(previous) and completed <= {r["geometry"] for r in rows}
        with path.open("a", encoding="utf8") as out:
            for row in rows:
                if row["geometry"] in completed:
                    continue
                env = env_for(row)
                pair = (None, None)
                actions = bytearray()
                while env.status is Status.RUNNING:
                    view = env.view
                    index = int(controller.scores(view, pair).argmax())
                    actions.append(index)
                    pair = view.fuel_distance, view.repair_distance
                    env.step(MOVES[index])
                result = dict(geometry=row["geometry"], tier=row["tier"], outcome=env.status.name,
                              steps=env.steps, refuels=env.refuels, repairs=env.repairs, actions=actions.hex())
                out.write(json.dumps(result) + "\n")
                out.flush()
                previous.append(result)
        print(split, len(previous), sum(r["outcome"] == "SUCCESS" for r in previous), flush=True)


if __name__ == "__main__":
    main()
