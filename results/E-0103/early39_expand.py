"""Дополнить согласованные старые развилки новыми проверенными решениями без подмены старых меток."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from early_family39 import LEADER
from early39_forks import OUT as FORKS
from early39_transfer_check import OUT as PANEL
from frontier_data import FOLDER
from leader39_choice_pack import OUT as BASE
from leader39_own_choices import OUT as GREEDY
from protocol import HERE, course, digest, read
from rotation_probe import action_map, transformed
from second_policy_decisions import orientations, save
from train_policy_drift import network

OUT = HERE/"early39-expansion"


def register():
    spec = dict(code=digest(Path(__file__)), base=digest(BASE/"data.json"),
                trials=digest(FORKS/"registration.json"), selection=digest(PANEL/"registration.json"),
                source=digest(LEADER/"weights.pt"), native=digest(FOLDER/"train.json"),
                packer=digest(HERE/"second_policy_decisions.py"), design=(
        "Run only if the early runner-up trial passes its confirmation threshold. The 301 previous "
        "parents, labels, and tensors stay first and byte-equivalent. Add only other native training "
        "parents from the preregistered minimum-gap selection without using ANY student results. "
        "Require no conflicting recommendation for the exact public state along the winning tape, "
        "and physically replay the entire win and loss under all eight orientations. Exclude new "
        "parents with any duplicate encoded decision already in the bank. Verify the alternative "
        "really was runner-up of the source. Keep earlier data as matched controls."))
    course.register(OUT/"data-registration.json", spec)


def key(grid, geometry, local):
    return sha256(grid.tobytes() + np.asarray(geometry, dtype="<i2").tobytes()
                  + local.astype("<f4").tobytes()).hexdigest()


def validate(row, tape, turn, mirror):
    mapping = action_map(turn, mirror)
    sim = course.CourseRide(transformed(row, turn, mirror))
    for t, cmd in enumerate(tape["commands"], 1):
        assert sim.step(mapping[int(cmd)])[1] == (t == tape["steps"])
    actual = sim.record()
    assert all(tape[k] == actual[k] for k in ("success", "status", "actual_return", "steps", "bumps",
                                              "shortest", "refuels", "repairs"))
    return mapping


def consistent(row, winning):
    env = course.CourseRide(row)
    decisions = {}
    conflict = False
    for cmd in winning["commands"]:
        view = env.view()
        if decisions.setdefault(view, cmd) != cmd:
            conflict = True
        env.step(int(cmd))
    assert env.record() == winning
    return not conflict


def main():
    register()
    torch.set_num_threads(1)
    probe = read(FORKS/"result.json")
    assert probe["eligible"]
    entries = read(PANEL/"selection.json")
    assert entries["sources"] == digest(FORKS/"result.json")
    bank = read(BASE/"data.json")
    assert digest(BASE/"native-states.npz") == bank["file"]
    with np.load(BASE/"native-states.npz", allow_pickle=False) as data:
        original = {k:data[k] for k in data.files}
    signatures = set(map(key, original["packed_grid"], original["geometry"], original["local"]))
    parents = bank["parents"].copy()
    assert len(parents) == 301 and not {p["task"] for p in parents}.intersection(entries["entries"])
    rows = {r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    source = read(GREEDY/"result.json")["cases"]
    net = network(LEADER/"weights.pt")
    extra = []
    rejected = {}
    counts = Counter()
    for tid, item in sorted(entries["entries"].items()):
        if (HERE/"verified-target.json").exists():
            return
        f = FORKS/"cases"/(tid+".json")
        ref = GREEDY/"cases"/(tid+".json")
        assert digest(f) == probe["cases"][tid] and digest(ref) == source[tid]
        step = item["step"]
        row = rows[tid]
        base = read(ref)["base"]
        alternative = read(f)["trials"][str(step)]["record"]
        assert base["commands"][:step] == alternative["commands"][:step] == item["prefix"]
        win, loss = (alternative, base) if item["helpful"] else (base, alternative)
        assert win["success"] and not loss["success"] and int(win["commands"][step]) == item["winner"]
        if not consistent(row, win):
            rejected[tid] = "conflicting actions along winning route"
            continue
        tag = dict(step=step, cmd=item["winner"], reward=win["actual_return"])
        pack = orientations(row, tag, win, net)
        order = np.argsort(-pack[0][4], kind="stable")[:2].tolist()
        assert order == [int(base["commands"][step]), int(alternative["commands"][step])]
        keys = [key(*part[:3]) for part in pack]
        if len(set(keys)) != 8 or not signatures.isdisjoint(keys):
            rejected[tid] = "decision already represented"
            continue
        signatures.update(keys)
        loser = int(loss["commands"][step])
        for ori, part in enumerate(pack):
            mirror, turns = divmod(ori, 4)
            moves = validate(row, loss, turns, bool(mirror))
            extra.append((*part, moves[loser]))
        parents.append(dict(task=tid, family=row["family"], step=step, helpful=item["helpful"],
                            winner=item["winner"], loser=loser, source=source[tid], trial=probe["cases"][tid]))
        counts["helpful" if item["helpful"] else "protective"] += 1
    columns = ("packed_grid", "geometry", "local", "winner", "prior", "weight", "loser")
    arrays = {}
    for k, values in zip(columns, zip(*extra, strict=True), strict=True):
        arrays[k] = np.concatenate((original[k], np.asarray(values, dtype=original[k].dtype)))
        assert np.array_equal(arrays[k][:301*8], original[k]) and len(arrays[k]) == 8*len(parents)
    dest = OUT/"native-states.npz"
    save(dest, arrays)
    course.register(OUT/"data.json", dict(registration=digest(OUT/"data-registration.json"),
                    selection=digest(PANEL/"selection.json"), file=digest(dest), parents=parents,
                    previous=301, added=counts, excluded=rejected, new_physical_pairs=len(extra),
                    eligible=counts["helpful"] >= 25))
    print("New blind decision labels", counts, "excluded", len(rejected), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--register"]:
        register()
    else:
        main()
