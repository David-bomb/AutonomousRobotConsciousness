"""Общий порядок передачи номинантов в GRPO. Сначала бюджет, внутри него ветви."""
from own_grpo_transfer import transfer
from protocol import HERE, digest, read


def transfer_nominees(nominees, budgets, parent):
    outcomes = []
    for budget in budgets:
        for origin, point in nominees.items():
            if (HERE / "verified-target.json").exists():
                return None
            folder = parent(point)
            if read(folder/"summary.json")["weights"] != point["weights"] or digest(folder/"weights.pt") != point["weights"]:
                raise ValueError(f"Nominee weights changed: {origin}")
            result, = transfer(origin, folder, (budget,))
            if result["dev"] >= 50 or (HERE / "verified-target.json").exists():
                return None
            outcomes.append(dict(origin=origin, **result))
    return outcomes
