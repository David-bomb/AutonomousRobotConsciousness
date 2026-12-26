"""Проверка решений замороженных сетей на сохранённых лентах E-0104. Новые действия не подаются."""
from collections import Counter
from pathlib import Path

from paired import (ARMS, CFG, HERE, CourseRide, PolicyLearner, course, digest, read,
                    register, torch, trainer)


@torch.no_grad()
def replay(folder, tasks, weights):
    plan = read(folder/"plan.json")
    assert plan["weights"] == digest(weights) and plan["ids"] == [r["name"] for r in tasks]
    net = PolicyLearner(CFG).net
    net.load_state_dict(torch.load(weights, map_location="cuda", weights_only=True)["state"])
    net.eval()
    tapes = {r["name"]:r for r in read(folder/"rides.json")}
    loops = {}
    count = unique = 0
    for start in range(0,len(tasks),32):
        active = [(CourseRide(course.enriched(r)),tapes[r["name"]],{}) for r in tasks[start:start+32]]
        cache = {}
        while active:
            views = [ride.view() for ride,_,_ in active]
            new = list(dict.fromkeys(v for v in views if v not in cache))
            if new:
                chosen = net(*trainer.tensors([trainer.encode(v) for v in new])).argmax(1).tolist()
                cache.update(zip(new,chosen))
                unique += len(new)
            keep = []
            for (ride, tape, positions), view in zip(active, views):
                count += 1
                t = ride.env.steps
                name = tape["name"]
                commands = tape["commands"]
                recorded = int(commands[t])
                assert cache[view] == recorded, (folder, name, t)
                if view in positions and name not in loops:
                    begin = positions[view]
                    period = t - begin
                    assert not tape["success"]
                    assert commands[begin:-period] == commands[t:]
                    loops[name] = dict(after=begin, period=period, commands=commands[begin:t],
                                       copies=(len(commands)-begin)//period, status=tape["status"])
                positions.setdefault(view,t)
                _, done = ride.step(recorded)
                if done:
                    assert ride.record() == tape
                else:
                    keep.append((ride,tape,positions))
            active = keep
    assert count == sum(x["steps"] for x in tapes.values())
    return dict(actions=count, distinct_in_batches=unique, episodes=len(tasks), mismatches=0,
                periods=dict(Counter(str(row["period"]) for row in loops.values())), loops=loops)


def main():
    if not __debug__:
        raise ValueError("Assertions required")
    archive = read(HERE/"verification.json")
    stage = course.bank("stage")
    checked = {"before":replay(HERE/"before",stage,HERE/"initial.pt")}
    for label, info in archive["blocks"].items():
        folder = HERE/label
        assert digest(folder/"stage/rides.json") == info["stage"]["tape"]
        checked[label] = replay(folder/"stage",stage,folder/"weights.pt")
    for arm in ARMS:
        folder = HERE/arm
        assert digest(folder/"dev/rides.json") == archive["dev"][arm]
        result = replay(folder/"dev",course.assess_rows("dev"),folder/"b12/weights.pt")
        checked[arm+"/dev"] = result
        print(arm, result["actions"],result["periods"])
    totals = {k:sum(r[k] for r in checked.values()) for k in ("episodes","actions","mismatches")}
    print(totals)
    register(HERE/"actions.json",dict(code=digest(Path(__file__)),verification=digest(HERE/"verification.json"),
                                     totals=totals,measurements=checked))


if __name__ == "__main__":
    main()
