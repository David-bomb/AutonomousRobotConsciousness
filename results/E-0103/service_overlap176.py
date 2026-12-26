"""Сопоставить на train шесть политик, прошедших одинаковые карты dev."""
from collections import Counter
from pathlib import Path
import torch

from protocol import HERE, course, digest, read
from frontier_data import FOLDER
from service_post48 import rows_of, SOURCE, TRIAL
from service_sequence49 import OUT as A, PARENTS as PA
from service_recover49 import OUT as B, PARENTS as PB
from service_sequence176 import OUT as C, PARENTS as PC

DET = HERE / "required62"
DEST = HERE / "service-followup" / "overlap-176.json"


def confirmed(root, parent, tag, rows):
    whole = read(root / "result.json")
    meta = read(root / "registration.json")
    assert whole["registration"] == digest(root / "registration.json")
    assert meta["train"] == digest(FOLDER / "train.json")
    assert meta["weights"][tag] == digest(parent / "weights.pt")
    part = root / tag
    verdict = read(part / "result.json")
    assert verdict["registration"] == whole["registration"]
    assert whole["results"][tag]["receipt"] == digest(part/"result.json")
    assert len(verdict["files"]) == 48
    tapes = []
    for i in range(0,960,20):
        f = part / f"{i:04d}.json"
        assert digest(f) == verdict["files"][f.name]
        tapes.extend(read(f))
    assert all(tape["name"] == row["name"] for tape,row in zip(tapes,rows,strict=True))
    assert sum(t["success"] for t in tapes) == verdict["counts"]["total"]["actual"]
    return tapes


def main():
    torch.set_num_threads(1)
    profiles = read(DET/"parents.json")
    assert digest(DET/"parents.json") == read(DET/"result.json")["records"]
    assert read(DET/"registration.json")["train"] == digest(FOLDER/"train.json")
    detours = {v["index"]:v for v in profiles}
    rows,_,base,_ = rows_of(0)
    assert len(rows) == 960 and len(detours) == 62
    assert {i for i,v in enumerate(rows) if v["shortest"] < v["feasible_length"]} == set(detours)
    assert all(rows[i]["task_id"] == v["id"] for i,v in detours.items())
    all_rows = set(range(960))
    masks = {"all": all_rows, "detour": set(detours), "other": all_rows-set(detours)}
    for kind in ("F","R","FR"):
        masks[kind] = {i for i,v in detours.items() if v["need"] == kind}
    for ref in ("zero","one","two","open"):
        masks[ref] = {i for i,v in detours.items() if v["reference"] == ref}
    assert sorted(len(masks[k]) for k in ("F","R","FR")) == [11,13,38]
    pairs = [(d,k,p) for d,actors in [(A,PA),(B,PB),(C,PC)] for k,p in actors.items()]
    actors = {"prior":base}
    weights = {"prior":digest(SOURCE/"weights.pt")}
    for root,tag,path in pairs:
        assert tag not in actors
        actors[tag] = confirmed(root,path,tag,rows)
        weights[tag] = digest(path/"weights.pt")
    assert len(set(weights.values())) == 7
    wins = {}
    counts = {}
    for key,rides in actors.items():
        assert all(t["success"] == (t["status"]=="SUCCESS") and len(t["commands"]) == t["steps"] for t in rides)
        wins[key] = {i for i,t in enumerate(rides) if t["success"]}
        stats = {}
        for label,idx in masks.items():
            first = wins["prior"] & idx
            now = wins[key] & idx
            stats[label] = dict(n=len(idx),wins=len(now),gain=len(now-first),loss=len(first-now),
                command_changes=sum(rides[i]["commands"] != base[i]["commands"] for i in idx),
                commands=sum(rides[i]["steps"] for i in idx),
                mean_return=sum(rides[i]["actual_return"] for i in sorted(idx))/len(idx),
                status=dict(Counter(rides[i]["status"] for i in idx)))
        counts[key] = stats
        print(key, *(stats[label]["wins"] for label in ("all","other","detour","F","R","FR","zero","one","two","open")),
              stats["all"]["gain"],stats["all"]["loss"],round(stats["all"]["mean_return"],5))
    assert len(wins["prior"]) == 373
    current = [v for k,v in wins.items() if k != "prior"]
    agree = {}
    for label,idx in masks.items():
        all_six = set.intersection(*current) & idx
        any_six = set.union(*current) & idx
        same = sum(len({v[i]["commands"] for k,v in actors.items() if k != "prior"}) == 1 for i in idx)
        agree[label] = dict(n=len(idx),common=len(all_six),union=len(any_six),same=same,
                            only_prior=len((wins["prior"] & idx) - any_six),
                            new_common=len(all_six-wins["prior"]))
    print("shared", agree["all"], agree["detour"])
    inputs = {str(f.relative_to(HERE).as_posix()):digest(f) for f in [FOLDER/"train.json", DET/"parents.json", TRIAL/"result.json",
                                                                    A/"result.json", B/"result.json", C/"result.json"]}
    course.register(DEST, dict(code=digest(Path(__file__)), inputs=inputs, weights=weights, scores=counts, agreement=agree,
        scope="Six post-GRPO actors on 960 native training tasks vs phase 144. Success and train return only. Unions are descriptive. No assessment, no updates."))


if __name__ == "__main__":
    main()
