"""Выбор команды на прежних 2048 учебных наблюдениях при консервативной поправке."""
from hashlib import blake2b
from pathlib import Path

import numpy as np
import torch

from conservative_returns import ARMS, OUT, original
from frontier_data import FOLDER
from maze.grid import destination
from policy_impl import MOVES, Navigator
from protocol import DONORS, course, digest, read


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    sample = original.OUT/"drift-sample.json"
    indices = np.asarray(read(sample)["indices"])
    data = original.load_states()
    def fingerprint(i):
        h = blake2b(digest_size=16)
        for field in ("grids", "geometry", "local"):
            h.update(data[field][i].tobytes())
        return h.digest()
    support = {fingerprint(i): 0 for i in indices}
    for i, a in enumerate(data["action"]):
        key = fingerprint(i)
        if key in support:
            support[key] |= 1 << int(a)
    masks = np.array([support[fingerprint(i)] for i in indices])
    assert len(indices) == len(support) == 2048 and masks.min() > 0
    layouts = {row["task_id"]: row["grid"] for row in read(FOLDER/"train.json")["native"]}
    parents = read(original.OUT/"data-registration.json")["parents"]
    def evaluate(path):
        net = Navigator().eval()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
        choices = []
        for start in range(0, len(indices), 32):
            part = indices[start:start+32]
            logits = net(torch.from_numpy(data["grids"][part]), torch.from_numpy(data["geometry"][part]).long(), torch.from_numpy(data["local"][part]))
            choices.extend(logits.argmax(1).tolist())
        bumps = 0
        for i, action in zip(indices, choices, strict=True):
            layout = layouts[parents[int(data["parent"][i])]]
            pos = tuple(int(v) for v in data["geometry"][i][:2])
            bumps += int(destination(layout, pos, MOVES[action]) is None)
        actions = np.array(choices)
        return actions, dict(bump=bumps, unsupported_in_own_data=int(np.count_nonzero((masks & (1 << actions)) == 0)), weights=digest(path))
    donor_actions, donor = evaluate(DONORS["grpo"])
    old = read(original.OUT/"drift-result.json")["results"]
    assert donor["bump"] == old["donor"]["bump"]
    results = {}
    for arm, folder in [("achieved", original.OUT), *((k, OUT) for k in ARMS)]:
        for step in original.STEPS:
            path = folder/"models"/arm/str(step)/"weights.pt"
            if not (path.parent/"summary.json").exists():
                continue
            actions, row = evaluate(path)
            row["same_as_donor"] = int((actions==donor_actions).sum())
            key = f"{arm}-{step}"
            if arm == "achieved":
                assert old[key] == row
            results[key] = row
    if not all(f"{arm}-{step}" in results for arm in ARMS for step in original.STEPS):
        print("Проверены прежние контрольные значения на 2048 входах. Ожидаются все новые снимки.", flush=True)
        return
    course.register(OUT/"drift.json", dict(sample=digest(sample), n=len(indices), donor=donor, results=results, code=digest(Path(__file__))))
    print({k:(v["bump"],v["unsupported_in_own_data"]) for k,v in results.items()}, flush=True)


if __name__ == "__main__":
    main()
