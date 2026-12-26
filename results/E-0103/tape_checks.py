"""Сверка сохранённых команд. Политика не вызывается, веса не изменяются."""
from protocol import course
from objectives import accepted

check_ride = course.check_ride
replay = course.replay


def check_group(entry, row, config, number, previous_updates):
    rides = entry["rides"]
    if (not rides or len(rides)!=config["group"] or entry["group"]!=number
            or entry["task"]!=row["task_id"] or "train" not in row["name"]
            or type(entry["updates"]) is not int or entry["updates"]<previous_updates):
        raise ValueError(f"Invalid training group {number}")
    for ride in rides:
        if ride["shortest"]!=row["feasible_length"]:
            raise ValueError(f"Wrong reference length at group {number}")
        check_ride(ride,row,training=True)
    wins=sum(r["success"] for r in rides)
    varying=len({r["actual_return"] for r in rides})>1
    if (entry["wins"]!=wins or entry["varying"] is not varying
            or entry["accepted"] is not accepted(config["method"],rides)):
        raise ValueError(f"Wrong training outcomes at group {number}")
