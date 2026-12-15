"""Audit registered train episodes, paired controls, returns and parameter changes from saved data."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "runs"


def records(name):
    return [json.loads(line) for line in (RUN / name).read_bytes().splitlines()]


def outcome(row):
    assert set(row["moves"]) <= set("01234567") and row["steps"] == len(row["moves"])
    assert row["success"] == int(row["status"] == "SUCCESS")
    services = int(row["repairs"] > 0) + int(row["refuels"] > 0)
    return row["success"] + .06 * services - .0005 * min(row["steps"],400)


def audit(last):
    assert last in (2,32)
    split_bytes = (RUN / "split.json").read_bytes()
    assert sha256(split_bytes).hexdigest() == "2772d069d6deeed480ae08a5270c62f27ea5971d8fbf0acb9f9205a624855da3"
    split = json.loads(split_bytes)
    by_bank = {"T00":Counter(), "T01":Counter()}
    progress = Counter()
    names = set()
    previous = None
    for stage, first, end in [("PH03",1,2),("PH04",3,32)][:1 if last==2 else 2]:
        assert (RUN / (stage+"-complete.json")).is_file()
        train = records(stage+"-train.jsonl")
        updates = records(stage+"-updates.jsonl")
        assert len(train) == 32*(end-first+1) and len(updates) == end-first+1
        for update in range(first,end+1):
            batch = train[(update-first)*32:(update-first+1)*32]
            changes = updates[update-first]
            assert changes["update"] == update and changes["device"] == "cuda:0"
            assert changes["steps"] == sum(r["steps"] for r in batch)
            assert changes["peak_bytes"] <= .45 * 1024**3
            if previous is not None:
                assert changes["sha_before"] == previous
            previous = changes["sha_after"]
            for idx,tag in enumerate(("turn","rank")):
                progress[tag+"_nonzero_reward_gradient"] += changes["episodic_grad"][idx] > 0
                progress[tag+"_changed_parameters"] += changes["sha_before"][idx] != changes["sha_after"][idx]
            progress["changed_probability"] += changes["probability_delta"] > 0
            progress["argmax_changes_on_panels"] += changes["probe_flips"]
            for k, row in enumerate(batch):
                bank = ("T00","T01")[k%2]
                i = k//2
                name = split[bank]["rl"][(update-1)*16+i]
                control = row["control"]
                assert name not in names and name == row["name"] == control["name"]
                assert row["bank"] == control["bank"] == bank and row["family"] == control["family"]
                names.add(name)
                assert row["seed"] == int(np.random.SeedSequence([40003,update,i,k%2]).generate_state(1)[0])
                assert abs(outcome(row)-row["sampled_return"]) < 1e-12
                assert abs(outcome(control)-row["baseline_return"]) < 1e-12
                stats = by_bank[bank]
                stats.update({"paired_maps":1, "sampled_success":row["success"],"control_success":control["success"],
                              "gained":int(bool(row["success"] and not control["success"])),
                              "lost":int(bool(control["success"] and not row["success"])),
                              "sampled_commands":row["steps"],"control_commands":control["steps"]})
    assert len(names) == 32*last
    result = dict(through_update=last,unique_maps=len(names),by_bank=by_bank,updates=progress,
                  split_sha256=sha256(split_bytes).hexdigest(), script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    with (HERE/f"rl-through-{last:02}.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result)


if __name__ == "__main__":
    audit(int(sys.argv[1]))
