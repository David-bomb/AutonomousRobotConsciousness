"""Выполнимые пары учебных стартов, лежащих на одном маршруте к цели, по семействам."""
from collections import defaultdict
from pathlib import Path
import random

from linked_inventory import agenda, ORDER, OUT
from frontier_data import FOLDER
from protocol import course, digest, read


def candidate(inner,outer):
    a=course.locate(inner["grid"],"A")
    b=course.locate(outer["grid"],"A")
    if a==b or outer["feasible_length"]<=inner["feasible_length"]:
        return None
    route=agenda(outer,[a,b])
    if route is None:
        return None
    env=course.CourseRide(outer)
    cut=None
    for i,action in enumerate(route):
        if env.env.position==a:
            cut=i
        env.step(int(action))
    if cut is None or cut==0 or len(route)-cut!=inner["feasible_length"]:
        return None
    native=course.CourseRide(inner)
    for action in route[cut:]:
        native.step(int(action))
    if native.record()["status"]!="SUCCESS":
        return None
    return dict(geometry=inner["geometry"],inner=inner["task_id"],outer=outer["task_id"],
                route=route,inner_start=cut,inner_length=inner["feasible_length"],outer_length=outer["feasible_length"])


def main():
    source=FOLDER/"train.json"
    banks={k:{r["geometry"]:r for r in v} for k,v in read(source).items()}
    assert len({r["family"] for r in banks["native"].values()})==10
    pairs={}
    for lo,hi in zip(ORDER,ORDER[1:]):
        by_family=defaultdict(list)
        for g in sorted(banks[lo].keys() & banks[hi].keys()):
            inner,outer=banks[lo][g],banks[hi][g]
            assert inner["fuel"]==outer["fuel"] and inner["health"]==outer["health"]
            item=candidate(inner,outer)
            if item:
                by_family[inner["family"]].append(item)
        pairs[lo+"-"+hi]=dict(by_family)
        print(lo,hi,{k:len(v) for k,v in sorted(by_family.items())},flush=True)
    inventories={k:{f:len(v) for f,v in bank.items()} for k,bank in pairs.items()}
    width=min((len(fam) for bank in pairs.values() for fam in bank.values()),default=0)
    width=min(12,width) if all(len(bank)==10 for bank in pairs.values()) else 0
    schedule={}
    if width>=2:
        for band,bank in pairs.items():
            schedule[band]={f:[{"inner":r["inner"],"outer":r["outer"]} for r in random.Random("E103-linked/"+band+f).sample(bank[f],width)]
                            for f in sorted(bank)}
    course.register(OUT/"paired-inventory.json",dict(train=digest(source),module=digest(Path(__file__)),
                    witness_algorithm=digest(Path(__file__).with_name("linked_inventory.py")),counts=inventories,verified=pairs))
    course.register(OUT/"tasks.json",dict(train=digest(source),inventory=digest(OUT/"paired-inventory.json"),width=width,pairs=schedule))
    print("balanced width",width,"pairs",sum(len(v) for b in schedule.values() for v in b.values()),flush=True)


if __name__=="__main__":
    main()
