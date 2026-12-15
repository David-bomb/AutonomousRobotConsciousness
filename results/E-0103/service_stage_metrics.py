"""Измерять поведение по сохранённым лентам. Сеть не получает разметку развилок."""
from collections import Counter
import json
import torch

from protocol import course, read, digest
from frontier_data import shape
from maze.interface import Move
from maze.grid import destination
from retry_candidates import rides
from train_policy_drift import network
from runtime import passed
from service_stage_data import OUT


def branch_report(rows, tapes):
    c = Counter()
    for x in rows:
        rec = tapes[x["name"]]
        req = x["required"]
        grid = tuple(x["grid"])
        c.update(total=1, wins=rec["success"], qualified=int(rec["qualified"]),
                 visited=int(bool(rec["services"])), steps=rec["steps"], bumps=rec["bumps"])
        c["order-"+(rec["services"] or "none")] += 1
        c["terminal-"+rec["status"]] += 1
        if not req:
            c["unnecessary"] += int(bool(rec["services"]))
            continue
        pos = course.locate(grid,"A")
        gx,gy = course.locate(grid,"B")
        bx,by = course.locate(grid,req[0])
        cross = (bx if gx!=pos[0] else pos[0], by if gy!=pos[1] else pos[1])
        turn = (cross[0]+(bx>cross[0])-(bx<cross[0]),cross[1]+(by>cross[1])-(by<cross[1]))
        arrived = decided = turned = visited = returned = False
        for cmd in rec["commands"]:
            old = pos
            pos = destination(grid,old,tuple(Move)[int(cmd)]) or old
            # Arrival can end the episode. Count the first command issued at the junction,
            # including a blocked command, exactly once even after a later return.
            if old == cross and not decided:
                decided = True
                c["first_turn"] += int(pos==turn)
            arrived |= pos==cross or old==cross
            turned |= old==cross and pos==turn
            visited |= pos==(bx,by)
            returned |= visited and pos==cross
        c.update(reached=int(arrived), decisions=int(decided), turned=int(turned), first_site=int(visited),
                 returned=int(returned), correct_order=int(rec["services"].startswith(req)),
                 returned_and_won=int(returned and rec["success"]))
    return dict(c)


def skills(tapes):
    rows = course.bank("stage")
    records = {x["name"]:x for x in tapes}
    assert len(records)==len(tapes)==len(rows)==100 and set(records)=={x["name"] for x in rows}
    sections = {}
    gates = {}
    for stage in (4,5):
        cases = [x for x in rows if x["stage"]==stage]
        assert len(cases)==20
        gates[str(stage)] = bool(passed(stage,[records[x["name"]] for x in cases]))
        for g in range(4):
            group = [x for x in cases if x["group"]==g]
            assert len(group)==5
            sections[f"{stage}-{g}"] = branch_report(group,records)
    return dict(groups=sections, gates=gates)


@torch.inference_mode()
def intermediate(folder):
    path = folder/"service-probe.json"
    weights = digest(folder/"weights.pt")
    if not path.exists():
        net = network(folder/"weights.pt")
        probes = read(OUT/"probes.json")
        cache = {}
        for vs in probes.values():
            for x in vs:
                cache[x["task_id"]] = x
        unique = list(cache.values())
        results = []
        for i in range(0,len(unique),24):
            results.extend(rides(net,unique[i:i+24],0.,95002))
        by_id = {x["task_id"]:t for x,t in zip(unique,results,strict=True)}
        report = {k:dict(n=len(vs), wins=sum(by_id[x["task_id"]]["success"] for x in vs),
            order=sum(by_id[x["task_id"]]["services"]==x["required"] for x in vs)) for k,vs in probes.items()}
        course.register(path,dict(weights=weights,bank=digest(OUT/"probes.json"),groups=report,tapes=by_id))
    data = read(path)
    assert data["weights"]==weights and data["bank"]==digest(OUT/"probes.json")
    return data["groups"]


def training(folder, data, n):
    counts, by_type, seen = Counter(), Counter(), set()
    with (folder.parent/"groups.jsonl").open(encoding="utf-8") as f:
        for i in range(n):
            g = json.loads(next(f))
            assert g["group"]==i+1
            by_type[g["kind"]] += 1
            seen.add(g["task"])
            counts.update(groups=1, failed=int(not g["wins"]), retries=int(g["kind"]=="retry"),
                          visits=len(g["rides"]), wins=g["wins"],
                          capped=sum(x["penalty"]>=.15 for x in g["rides"]),
                          reward=sum(x["actual_return"] for x in g["rides"]))
    return dict(**counts, by_type=dict(by_type), starts=len(seen),
                geometries=len({shape(data[k]["grid"]) for k in seen}))
