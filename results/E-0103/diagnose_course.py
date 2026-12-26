"""Этапный аудит выбора обязательного сервиса. Только сохранённые поездки E-0095."""
import argparse
from collections import Counter
from protocol import HERE, course, read, save
from maze.grid import destination, wave
from maze.interface import Move


def inspect(rides_path):
    layout = {r["name"]:r for r in course.bank("stage")}
    stats = {}
    choices = []
    for record in read(rides_path):
        row = layout[record["name"]]
        if row["stage"] not in (4,5):
            continue
        required = row["required"]
        key = f"s{row['stage']}-" + (required or "optional")
        counts = stats.setdefault(key,Counter())
        counts["cases"] += 1
        counts["success"] += record["success"]
        counts["qualified"] += record["qualified"]
        counts["any_seen_in_ordered_services"] += bool(record["services"])
        if not required:
            continue
        target = required[0]
        grid = tuple(row["grid"])
        dist = {p:d for p,d,_ in wave(grid,[course.locate(grid,"B")])}
        sites = [(x,y) for y,line in enumerate(grid) for x,ch in enumerate(line) if ch==target]
        station = {p:d for p,d,_ in wave(grid,sites)}
        ride = course.CourseRide(row)
        counts["visited_first_required"] += target in record["services"]
        for i, a in enumerate(record["commands"]):
            p = ride.env.position
            choices_from_here = [destination(grid,p,move) for move in Move]
            toward_site = [j for j,t in enumerate(choices_from_here) if t and station[t]<station[p]]
            toward_goal = [j for j,t in enumerate(choices_from_here) if t and dist[t]<dist[p]]
            if toward_site and toward_goal and set(toward_site).isdisjoint(toward_goal):
                counts["reached_distinct_choice"] += 1
                counts["chose_toward_site"] += int(a) in toward_site
                v = ride.view()
                choices.append(dict(name=row["name"], step=i+1, position=p, window=v.window, delta=[v.dx,v.dy],
                                    distances=[v.fuel_distance,v.repair_distance], previous=str(v.last_move),
                                    moved=v.moved, chosen=list(Move)[int(a)].name, required=target,
                                    nearer_site=[list(Move)[j].name for j in toward_site],
                                    nearer_goal=[list(Move)[j].name for j in toward_goal],
                                    success=record["success"], services=record["services"]))
                break
            ride.step(int(a))
            if target in ride.services:
                break
    out = rides_path.parent / "service-choice.json"
    save(out,dict(stage_bank="E-0095",stats=stats,choices=choices))
    print(rides_path.relative_to(HERE), dict((k,dict(v)) for k,v in stats.items()), flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",nargs="+")
    for folder in parser.parse_args().folder:
        inspect(HERE/folder/"stage/rides.json")
