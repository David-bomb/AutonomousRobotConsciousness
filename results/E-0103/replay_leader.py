"""Независимый жадный проезд лучшей замороженной политики на всех 100 разрешённых картах dev."""
from pathlib import Path
import torch

from protocol import DEV, HERE, course, digest, read
from policy_impl import load_policy, MOVES


def replay(folder):
    point=read(folder/"summary.json")
    weights=folder/"weights.pt"
    assert digest(weights)==point["weights"]
    output=folder/"dev-native-cpu-replay.json"
    if output.exists():
        saved=read(output)
        assert saved["weights"]==point["weights"] and saved["bank"]==digest(DEV) and saved["dev"]==point["dev"]
        assert saved["tape"]==digest(folder/"dev/rides.json")
        return saved
    bank=course.assess_rows("dev")
    assert len(bank)==len({r["name"] for r in bank})==100
    tape=read(folder/"dev/rides.json")
    assert len(tape)==100 and set(r["name"] for r in tape)==set(r["name"] for r in bank)
    expected={r["name"]:r for r in tape}
    choose=load_policy(weights)
    commands=wins=0
    for row in bank:
        ride=course.CourseRide(course.enriched(row))
        cache={}
        done=False
        while not done:
            view=ride.view()
            if view not in cache:
                cache[view]=MOVES.index(choose(view))
            _,done=ride.step(cache[view])
        record=ride.record()
        if record!=expected[row["name"]]:
            raise ValueError(f"Native CPU ride differs: {row['name']}")
        wins+=record["status"]=="SUCCESS"
        commands+=len(record["commands"])
    assert wins==point["dev"]
    receipt=dict(branch=folder.parent.name,budget=point["config"]["budget"],weights=digest(weights),
        bank=digest(DEV),tape=digest(folder/"dev/rides.json"),n=len(bank),dev=wins,commands=commands,
        device="CPU, independent greedy native termination",all_records_equal=True,verifier=digest(Path(__file__)))
    course.register(output,receipt)
    return receipt


def main():
    torch.set_num_threads(1)
    snapshots=[(read(path)["dev"],path.parent) for path in (HERE/"runs").glob("*/*/summary.json")]
    best=max(score for score,folder in snapshots)
    with torch.inference_mode():
        for score,folder in snapshots:
            if score==best:
                print(replay(folder),flush=True)


if __name__=="__main__":
    main()
