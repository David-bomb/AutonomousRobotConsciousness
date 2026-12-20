"""Парный разбор E-0104. Читает только подтверждённые учебные и открытые результаты."""
from collections import Counter
import math
from pathlib import Path

from paired import HERE, REG, ARMS, QUOTAS, course, digest, read, register
from audit_maps import task_id, legal_edges


def outcomes(tape):
    return {r["name"] for r in tape if r["success"]}


def compare(a, b, names):
    base, new = names & a, names & b
    gain, loss = len(new-base), len(base-new)
    return dict(n=len(names),frozen=len(base),adaptive=len(new),diff=len(new)-len(base),
                both=len(base & new),gained=gain,lost=loss,neither=len(names - base - new))


def end_state(row, ride, need):
    grid = row["grid"]
    p = course.locate(grid, "A")
    trail = [p]
    entered, nearby = {}, {}
    visits = Counter()
    for i, token in enumerate(ride["commands"], 1):
        for x in range(max(0,p[0]-1),min(len(grid[0]),p[0]+2)):
            for y in range(max(0,p[1]-1),min(len(grid),p[1]+2)):
                if grid[y][x] in "FR":
                    nearby.setdefault(grid[y][x],i)
        dest = {a:(q,s) for a,q,s in legal_edges(grid,p)}
        # The independent solver keeps only one of the blocked commands.
        p, symbol = dest.get(int(token),(p,"."))
        if symbol in "FR":
            entered.setdefault(symbol,i)
            visits[symbol] += 1
        trail.append(p)
    assert (visits["F"],visits["R"]) == (ride["refuels"],ride["repairs"])
    assert sum(a == b for a,b in zip(trail,trail[1:])) == ride["bumps"]
    missing = [k for k in need if k not in entered]
    if ride["success"]:
        assert not missing and p == course.locate(grid,"B")
        service = "finish"
    elif not need:
        service = "optional"
    elif not missing:
        service = "served_failed"
    elif any(k not in nearby for k in missing):
        service = "outside_window"
    else:
        service = "in_window_missed"
    suffix = trail[-9:]
    if ride["success"]:
        tail = "finish"
    elif len(suffix) < 9:
        tail = "short"
    elif len(set(suffix)) == 1:
        tail = "stuck"
    elif any(suffix[period:] == suffix[:-period] for period in (2,3,4)):
        tail = "cycle"
    else:
        tail = "other"
    return dict(status=ride["status"],service=service,nearby=nearby,entered=entered,
                tail=tail,steps=ride["steps"],bumps=ride["bumps"],actual_return=ride["actual_return"])


def paired_dev(verified):
    witnesses = read(HERE/"witnesses.json")
    dev = course.assess_rows("dev")
    names = {r["name"] for r in dev}
    tapes = {}
    for arm in ARMS:
        path = HERE/arm/"dev/rides.json"
        assert digest(path) == verified["dev"][arm]
        tapes[arm] = {r["name"]:r for r in read(path)}
        assert names == tapes[arm].keys()
    a, b = [outcomes(tapes[k].values()) for k in ARMS]
    result = dict(all=compare(a,b,names),changes=dict(gained=sorted(b-a),lost=sorted(a-b)))
    details = {}
    for row in dev:
        name = row["name"]
        witness = witnesses[task_id(row)]
        d = witness["shortest"]
        need = "".join(k for k,deadline in (("F",row["fuel"]),("R",2*row["health"])) if d>deadline)
        kind = "detour" if d>witness["geometric"] else "on_path" if need else "optional"
        first, second = [tapes[k][name]["commands"] for k in ARMS]
        diff = next((i for i,(l,r) in enumerate(zip(first,second),1) if l!=r),None)
        details[name] = dict(kind=kind, need=need, shortest=d, geometric=witness["geometric"],
                             family=row["family"],first_difference=diff,
                             **{arm:end_state(row,tapes[arm][name],need) for arm in ARMS})
    for key in ("kind","family","need"):
        result[key] = {g:compare(a,b,{n for n in names if details[n][key]==g})
                       for g in sorted({r[key] for r in details.values()})}
    result["required"] = compare(a,b,{n for n in names if details[n]["need"]})
    assert result["required"]["n"] == 85 and result["kind"]["detour"]["n"] == 8
    for arm in ARMS:
        rows = list(tapes[arm].values())
        result[arm] = dict(mean_return=sum(r["actual_return"] for r in rows)/len(rows),
                           commands=sum(r["steps"] for r in rows),collisions=sum(r["bumps"] for r in rows),
                           **{key:dict(Counter(d[arm][key] for d in details.values()))
                              for key in ("status","service","tail")})
    n = len(a^b)
    result["discordant"] = n
    result["exact_p_two_sided"] = min(1.,2*sum(math.comb(n,i) for i in range(min(len(b-a),len(a-b))+1))/2**n)
    register(HERE/"paired-dev.json",details)
    return result


def summarize(steps):
    total = sum(s["episodes"] for s in steps)
    counts = sum((Counter(v["groups"]) for v in steps), Counter())
    group_count = counts["count"]
    assert group_count*4 == total
    sums = {k:sum(v[k] for v in steps) for k in ("episodes","commands","updates","successes",
                                                 "retry","collisions","reached_cap")}
    sums.update(groups=dict(counts),informative_fraction=counts["informative"]/group_count,
                mean_return=sum(v["mean_return"]*v["episodes"] for v in steps)/total,
                missing=sum(len(v["missing"]) for v in steps))
    return sums


def report():
    verified = read(HERE/"verification.json")
    assert verified["registration"] == digest(REG)
    blocks = verified["blocks"]
    results = dict(dev=paired_dev(verified),before=verified["before"],verification=digest(HERE/"verification.json"),
                   code=digest(Path(__file__)))
    for arm in ARMS:
        steps = [blocks[f"{'common' if i<=6 else arm}/b{i:02}"] for i in range(1,13)]
        assert [x["episodes"] for x in steps] == list(QUOTAS)
        results[arm] = dict(total=summarize(steps), separate=summarize(steps[6:]),
                            teaching=summarize(steps[6:11]), final_stage=steps[-1]["stage"])
    register(HERE/"result.json", results)
    print(results["dev"]["all"])
    for arm in ARMS:
        print(arm,results[arm]["total"])


if __name__ == "__main__":
    report()
