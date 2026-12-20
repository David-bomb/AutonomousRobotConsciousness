"""Независимый жадный проезд лучшей замороженной политики на всех 100 разрешённых картах dev."""
from pathlib import Path
from datetime import datetime, timezone
import torch

from protocol import DEV, HERE, course, digest, read
from policy_impl import load_policy, MOVES


def checked_receipt(folder,point,saved):
    """Validate a cached CPU replay without making a new policy decision."""
    from review_revision import original_digest
    from verify_series import evaluate
    verifier = Path(__file__)
    bank = course.assess_rows("dev")
    if (saved.get("all_records_equal") is not True
            or saved.get("verifier") not in {digest(verifier),original_digest(verifier)}
            or saved.get("device")!="CPU, independent greedy native termination"
            or saved.get("n")!=100 or saved.get("bank")!=digest(DEV)
            or saved.get("branch")!=folder.parent.name or saved.get("budget")!=point["config"]["budget"]
            or saved.get("weights")!=point["weights"] or saved.get("dev")!=point["dev"]
            or saved.get("tape")!=digest(folder/"dev/rides.json")
            or saved.get("commands")!=sum(r["steps"] for r in read(folder/"dev/rides.json"))):
        raise ValueError(f"Invalid native CPU replay for {folder}")
    evaluate(folder,point,{"dev":{row["name"] for row in bank}})
    return saved


def replay(folder):
    point=read(folder/"summary.json")
    weights=folder/"weights.pt"
    if digest(weights)!=point["weights"]:
        raise ValueError(f"Wrong frozen weights at {folder}")
    output=folder/"dev-native-cpu-replay.json"
    if output.exists():
        return checked_receipt(folder,point,read(output))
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
    if wins!=point["dev"]:
        raise ValueError(f"Wrong dev score at {folder}")
    receipt=dict(branch=folder.parent.name,budget=point["config"]["budget"],weights=digest(weights),
        bank=digest(DEV),tape=digest(folder/"dev/rides.json"),n=len(bank),dev=wins,commands=commands,
        device="CPU, independent greedy native termination",all_records_equal=True,verifier=digest(Path(__file__)))
    if wins>=50 and folder.parent.parent.name!="runs":
        receipt["verified_at"]=datetime.now(timezone.utc).isoformat()
    checked_receipt(folder,point,receipt)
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
