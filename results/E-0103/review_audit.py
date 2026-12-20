"""Сверка зафиксированных оценок E-0103 и новый CPU-повтор первой сети с 39/100."""
from pathlib import Path
import torch

from protocol import HERE, course, digest, read
from policy_impl import load_policy, MOVES
import runtime
from night import check_config
from verify_series import evaluate
from review_revision import original_digest

REVIEW = HERE/"review-20261212"
PAUSE = HERE/"pause-20261212-1410"


def verify_scores(banks):
    audit = read(REVIEW/"evaluation-audit.json")
    inventory = read(PAUSE/"inventory.json")
    assert digest(PAUSE/"inventory.json")==audit["inventory"]
    assert audit["stage_rules"]==digest(Path(runtime.__file__))
    assert audit["verifier"]==original_digest(HERE/"verify_series.py")
    assert inventory["folders"].keys()==audit["folders"].keys()
    ids = {split:set(rows) for split,rows in banks.items()}
    for key, sha in inventory["folders"].items():
        folder = HERE/key
        assert digest(folder/"summary.json")==sha
        frozen = read(folder/"summary.json")
        pins = audit["folders"][key]
        assert digest(folder/"config.json")==pins["config"]
        assert frozen["config"]==read(folder/"config.json")["config"]
        check_config(folder.parent, frozen["config"])
        assert evaluate(folder,frozen,ids,banks["stage"])==pins["weights"]
        for split in banks:
            assert digest(folder/split/"rides.json")==pins[split]
    print("Verified snapshots",len(inventory["folders"]),flush=True)


@torch.inference_mode()
def replay(banks):
    reference = read(PAUSE/"receipt.json")["reference"]
    folder = HERE/reference
    weights = folder/"weights.pt"
    assert digest(weights)==read(folder/"summary.json")["weights"]
    choose = load_policy(weights)
    result = dict(reference=reference,weights=digest(weights))
    for split,rows in banks.items():
        path = folder/split/"rides.json"
        records = {row["name"]:row for row in read(path)}
        assert len(records)==100 and records.keys()==rows.keys()
        finished = commands = passed = 0
        for name,row in rows.items():
            env = course.CourseRide(course.enriched(row))
            cache = {}
            done = False
            while not done:
                view = env.view()
                if view not in cache:
                    cache[view] = MOVES.index(choose(view))
                _,done = env.step(cache[view])
            if env.record()!=records[name]:
                raise ValueError(f"Different greedy CPU ride on {name}")
            finished += int(env.record()["status"]=="SUCCESS")
            commands += env.record()["steps"]
            if split=="stage":
                passed += int(runtime.qualify(env.record(),row))
        result[split] = dict(maps=len(rows),finishes=finished,commands=commands,tape=digest(path))
        if split=="stage":
            result[split]["qualified"] = passed
    return result


if __name__=="__main__":
    torch.set_num_threads(1)
    banks = {"dev":{r["name"]:r for r in course.assess_rows("dev")},
             "stage":{r["name"]:r for r in course.bank("stage")}}
    verify_scores(banks)
    print(replay(banks))
