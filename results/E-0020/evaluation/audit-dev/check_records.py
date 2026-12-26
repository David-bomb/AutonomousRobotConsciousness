"""Пересчёт из существующих журналов. Никаких обращений к симулятору."""
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
SPLIT = EXP.parent / "E-0018/data"


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pairs(left, right, levels):
    def indexed(path):
        data = rows(path)
        assert len(data) == 100
        assert {r["name"]:r["family"] for r in data} == levels
        assert all(r["success"] == int(r["status"] == "SUCCESS") and len(r["moves"]) == r["steps"] for r in data)
        return {r["name"] for r in data if r["success"]}
    a,b = indexed(left), indexed(right)
    return {"start":len(a),"end":len(b),"gains":sorted(b-a),"losses":sorted(a-b),
            "left_sha256":sha(left),"right_sha256":sha(right)}


def audit():
    train,dev = [SPLIT / (split+".jsonl") for split in ("train","dev")]
    assert sha(train) == "e219d33909baff8134ad24dd7023ff5c9e851e8911ed26eef3fed9782b05ee65"
    assert sha(dev) == "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    train_ids = {r["name"] for r in rows(train)}
    levels = {r["name"]:r["family"] for r in rows(dev)}
    assert len(train_ids)==500 and len(levels)==100 and not train_ids.intersection(levels)
    roles = {"I00:I02":(HERE/"I04a/outcomes.jsonl", HERE/"I04b/outcomes.jsonl"),
             "I03:I02":(EXP/"itinerary/runs/I03/single.jsonl", HERE/"I04b/outcomes.jsonl"),
             "R00:R02D8":(EXP/"resource/runs/R00/episodes.jsonl", HERE/"R03/outcomes.jsonl"),
             "R00A:R00":(EXP/"resource/runs/R00A/episodes.jsonl", EXP/"resource/runs/R00/episodes.jsonl"),
             "S00:S02":(EXP/"spatial/runs/E20-S00/dev.jsonl", HERE/"S04/outcomes.jsonl"),
             "S03:S02":(EXP/"spatial/runs/E20-S03/dev.jsonl", HERE/"S04/outcomes.jsonl")}
    rl = {}
    for branch, phases, log, updatekey in [
            ("itinerary", ("I01","I02"), "train.jsonl", "update"),
            ("resource", ("R01P","R02T"), "episodes.jsonl", "iteration"),
            ("spatial", ("E20-S01",), "train.jsonl", "update")]:
        for phase in phases:
            root = EXP/branch/"runs"/phase
            episodes = rows(root/log)
            updates = rows(root/"updates.jsonl")
            assert all(r["name"] in train_ids and len(r["moves"]) == r["steps"] for r in episodes)
            assert {r[updatekey] for r in episodes} == {r[updatekey] for r in updates}
            entry = {"native_train_episodes":len(episodes), "updates":len(updates),
                     "episodes_sha256":sha(root/log), "updates_sha256":sha(root/"updates.jsonl")}
            if branch == "resource":
                meta = json.loads((root/"manifest.json").read_bytes())
                entry.update(devices=meta["parameter_devices"], delta_l2_min=min(r["delta_l2"] for r in updates),
                             first_update_panel=updates[0]["first_update_panel"])
            elif branch == "spatial":
                entry.update(devices=sorted({r["device"] for r in updates}),
                             delta_l2_min=min(r["parameter_delta_l2"] for r in updates),
                             logit_delta_min=min(r["logit_delta_max"] for r in updates),
                             changes=[r["changed_greedy_samples"] for r in updates])
            else:
                entry.update(devices=sorted({r["device"] for r in updates}),
                             max_weight_change_min=min(max(r["max_weight_change"].values()) for r in updates),
                             logit_delta_min=min(r["max_logit_change"] for r in updates),
                             changes=[r["changed_argmax"] for r in updates])
            rl[phase] = entry
    files = {"I": {k:EXP/"itinerary/runs/I02"/f"rl-{k:02}.jsonl" for k in (4,8,16,24)},
             "S": {k:EXP/"spatial/runs/E20-S02"/f"u{k}.jsonl" for k in (4,8)},
             "R": {k:EXP/"resource/runs"/tag/"episodes.jsonl" for k,tag in [(2,"R01D"),(6,"R02D4"),(10,"R02D8")]}}
    ranked = {}
    for branch, options in files.items():
        scores = {}
        for k, path in options.items():
            rs = rows(path)
            assert len(rs)==100 and {r["name"]:r["family"] for r in rs} == levels
            wins = [r for r in rs if r["status"]=="SUCCESS"]
            scores[k] = (len(wins), sum(r["steps"] for r in wins))
        best = max(scores, key=lambda k:(scores[k][0], -scores[k][1] if branch=="I" else 0, -k))
        ranked[branch] = {"success_and_successful_steps":scores,"selected_update":best}
    return {"train_sha256":sha(train),"dev_sha256":sha(dev),
            "pairs":{label:pairs(*paths,levels) for label,paths in roles.items()}, "rl":rl, "ranking":ranked}


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2))
