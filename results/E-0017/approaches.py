"""После поездок отделить ошибку направления к сервису от выбора самого сервиса."""
import argparse
from collections import Counter
import json

from trials import HERE, MOVES, Environment, cases, read
from maze.frontier_reserve import _lengths, _optimistic
from maze.grid import destination, locations
from maze.pilot_automaton import Mode
from maze.resource_automaton import Service, possible_directions


def departure(env, failed):
    view = env.view
    goal = env.level.goal
    known = _lengths(view.memory, view.position)
    to_goal = _lengths(env.level.grid, goal)
    fields = (to_goal, env._lengths["F"], env._lengths["R"])
    progress = {}
    for label, field in zip(("goal", "fuel", "repair"), fields):
        length = field.get(view.position)
        progress[label] = [m.name for m in MOVES if m.name in failed["viable"] and length
                           and field.get(destination(env.level.grid, view.position, m)) == length-1]
    return dict(split=failed["split"], map=failed["map"], step=failed["step"], fuel=view.fuel,
                true_goal=to_goal[view.position], optimistic_goal=_lengths(_optimistic(view.memory), goal)[view.position],
                known_stops={k:sum(p in known for p in locations(view.memory,k)) for k in "FR"},
                stops={k:len(locations(view.memory,k)) for k in "FR"}, saving_progress=progress)


def inspect(agent):
    rows = read(agent)
    levels = {case[:2]: case[4] for case in cases()}
    failures = json.loads((HERE / f"{agent}-failures.json").read_bytes())
    results = []
    departures = []
    for failed in failures:
        if not failed.get("initial"):
            continue
        modes = [m for m in (Mode.FUEL, Mode.REPAIR) if failed.get("mode", "").endswith(m.value)]
        key = failed["split"], failed["map"]
        env = Environment(levels[key])
        previous_view = None
        for digit in rows[key]["actions"][:failed["step"]-1]:
            previous_view = env.view
            env.step(MOVES[int(digit)])
        if failed["refuels"] and failed["repairs"]:
            departures.append(departure(env, failed))
        if not modes:
            continue
        mode = modes[0]
        kind = int(mode == Mode.REPAIR)
        previous = (previous_view.fuel_distance, previous_view.repair_distance)[kind] if previous_view else None
        v = env.view
        measured = (v.fuel_distance, v.repair_distance)[kind]
        stock = v.fuel if not kind else 2*v.health-env.steps%2
        symbol = "FR"[kind]
        service = Service(mode, stock, measured, tuple(locations(v.memory, symbol)))
        public = [m.name for m in possible_directions(v, service, previous)]
        # Полное поле здесь принадлежит внешнему диагносту. У контроллера
        # такого поля и запросов к нему нет.
        descent = [m.name for m in MOVES if (q := destination(env.level.grid, v.position, m))
                   and env._lengths[symbol].get(q) == measured-1]
        rescuing = sorted(set(descent).intersection(failed["viable"]))
        results.append(dict(split=key[0], map=key[1], mode=mode.value, step=failed["step"],
                            slack=stock-measured, move=failed["move"], public=public,
                            descent=descent, rescuing_descent=rescuing))
    path = HERE / f"{agent}-approaches.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf8")
    (HERE / f"{agent}-departures.json").write_text(json.dumps(departures, ensure_ascii=False, indent=1), encoding="utf8")
    print(Counter((r["mode"], bool(r["rescuing_descent"]), r["move"] in r["descent"])
                  for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent")
    inspect(parser.parse_args().agent)
