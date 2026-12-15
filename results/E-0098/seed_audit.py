"""Проверка начальных тензоров и старых регистраций без обучения или заездов."""
import json
import torch

from study import ARMS, BLOCKS, HERE, digest, learning, read, trainer


def audit():
    result = {}
    for name, seed in ARMS:
        folder = HERE/f"{name}-{seed}"
        initial = folder/"initial.pt"
        summary = read(folder/"result.json")
        if summary["seed"] != seed or summary["initial"] != digest(initial):
            raise ValueError(f"Initial model mismatch in {folder}")
        saved = torch.load(initial, map_location="cpu", weights_only=True)["state"]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = learning.Navigator().state_dict()
        if saved.keys() != model.keys() or any(not torch.equal(saved[k], v) for k,v in model.items()):
            raise ValueError(f"Seed {seed} does not reproduce {initial}")
        for tier, n in BLOCKS:
            path = folder/f"p{tier}-n{n}"/"registered.json"
            original = read(path)
            deck = trainer.deck_seed_for(tier, (16,32,80).index(n))
            result[path.relative_to(HERE).as_posix()] = dict(
                sha256=digest(path), recorded_seed=original["seed"], model_seed=seed, deck_seed=deck,
                mismatch=original["seed"] != seed)
    return result


if __name__ == "__main__":
    result = audit()
    correction = HERE/"seed-audit.json"
    if correction.exists():
        if read(correction) != result:
            raise ValueError("Model or deck seeds differ from the audit")
    else:
        with correction.open("x", encoding="utf-8", newline="\n") as out:
            print(json.dumps(result, indent=2), file=out)
    print("Registered",len(result),"mismatches",sum(r["mismatch"] for r in result.values()))
