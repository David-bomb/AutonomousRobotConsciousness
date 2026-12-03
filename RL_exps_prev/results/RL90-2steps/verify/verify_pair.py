"""Два равных полных наблюдения в штатном симуляторе и физические проходы до B."""
import json
import sys

from audit import DIPLOM, HERE, DIRS, Replay, check, save

sys.path.insert(0,str(DIPLOM))
from maze.environment import Environment, Status
from maze.interface import Move
from maze.levels import Level


def main():
    fixture = json.loads((HERE/"pair-witness.json").read_bytes())
    views, receipts = [], []
    moves = tuple(Move)
    for part in ("original","counterfactual"):
        row = dict(grid=fixture["grid_"+part],fuel=fixture["fuel"],health=fixture["health"])
        level = Level.parse("\n".join(["fixture", f'{row["fuel"]} {row["health"]}', *row["grid"]]))
        env = Environment(level, health_period=2)
        views.append(env.view)
        replay = Replay(row, instruments=True)
        goals = replay.shortest([replay.goal])
        after = []
        for a,d in enumerate(DIRS):
            p = replay.target(*replay.xy,*d) or replay.xy
            # No site is one step from A on this pair.
            check(replay.grid[p[1]][p[0]] not in "FRB", "Сервис рядом со стартом")
            bound = min(replay.distances["F"][p],goals[p])
            after.append(dict(move=moves[a].name, fuel=row["fuel"]-1, shortest_to_F_or_B=bound))
        reachable = [a for a,x in enumerate(after) if x["shortest_to_F_or_B"] <= x["fuel"]]
        check(reachable == fixture["necessary_"+part], part)
        for a in fixture["successful_"+part]:
            env.step(moves[a])
        check(env.status is Status.SUCCESS, part)
        receipts.append(dict(map=part, steps=env.steps, first=moves[fixture["successful_"+part][0]].name,
                             fuel_health=[env.fuel,env.health],outcome=env.status.name,resource_bound=after))
    check(views[0] == views[1], "Контрпример имеет разные Observation на старте")
    view = views[0]
    result = dict(source=fixture["source"],same_full_observation=True,position=view.position,window=view.window,
                  dx=view.dx,dy=view.dy,dF=view.fuel_distance,dR=view.repair_distance,fuel=view.fuel,health=view.health,
                  previous=[None,None],episodes=receipts,
                  upper_bound_each_map_equiprobable="1/2", scope="Равновероятная пара исходной учебной карты и скрытой модификации.")
    save(HERE/"pair-verification.json",result)
    print([(r["first"],r["steps"],r["outcome"]) for r in receipts], view.fuel_distance,view.repair_distance)


if __name__ == "__main__":
    main()
