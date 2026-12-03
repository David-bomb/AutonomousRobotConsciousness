"""Проверки готового контроллера на синтетических входах за пределами числа станций в train."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

from maze.environment import Environment, Status
from maze.levels import Level
from policy import BlindView, MOVES, Policy


def probes(factory):
    results = []
    for middle in ["", "F" * 12, "R" * 13, "FR" * 13, "FR" * 5 + "." * 26 + "FR" * 7]:
        level = Level.parse("\n".join(["corridor", "100 100", "A." + middle + ".B"]))
        env, agent, shadow = Environment(level), factory(), factory()
        actions = []
        while env.status is Status.RUNNING:
            obs = env.view
            action = agent.choose(BlindView.observe(obs))
            different = BlindView.observe(replace(obs, fuel=1, health=2))
            if shadow.choose(different) != action:
                raise ValueError("Разные ходы при подмене скрытых уровней")
            actions.append(str(MOVES.index(action)))
            env.step(action)
        results.append(dict(fuel_sites=middle.count("F"), repair_sites=middle.count("R"),
                            status=env.status.name, refuels=env.refuels, repairs=env.repairs,
                            moves="".join(actions)))
    for grid in [("A..B", "####", "FR.."), ("A#B", "###", "F#R")]:
        env = Environment(Level.parse("\n".join(["unreachable", "6 8", *grid])))
        view = BlindView.observe(env.view)
        assert view.fuel_distance is None and view.repair_distance is None
        assert factory().choose(view) in MOVES
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.model.suffix == ".pt":
        from actor.actor import Actor
        factory = lambda: Actor.load(args.model)
    else:
        weights = json.loads(args.model.read_bytes())["weights"]
        factory = lambda: Policy(weights)
    result = probes(factory)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print([(r["fuel_sites"], r["repair_sites"], r["status"]) for r in result])
