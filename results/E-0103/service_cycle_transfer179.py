"""Самостоятельные поездки после 66 групп фазы 179. Только 124 задачи train на ветвь."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import torch

from protocol import HERE, course, digest, read, SEED
from service_post48 import rows_of
from service_radial47 import policy
from retry_candidates import rides
from service_cyclelesson48 import OUT as TRIAL, FOLDER, SOURCE, prepare, ALG, LESSONS, COUNTS, SEEDS

OUT = HERE/"cycletransfer179"


def cycle(row,t):
    sim = course.CourseRide(row)
    states = {}
    first = None
    period = 0
    history = []
    for j,c in enumerate(t["commands"]):
        view = sim.view()
        if first is None and view in states:
            first = states[view]
            period = j-first
        if first is None:
            states[view] = j
            history.append(view)
        else:
            pos = first+(j-first)%period
            assert view == history[pos] and c == t["commands"][pos]
        assert sim.step(int(c))[1] == (j+1==t["steps"])
    assert sim.record()==t and not (period and t["success"])
    return dict(period=period, first=first)


def audit_branch(outcome, rows, prior, roles, orders, registry):
    seed = outcome["seed"]
    lesson = outcome["lesson"]
    method = outcome["method"]
    key = f"{method}-{lesson}-{seed}"
    path = HERE/"runs"/f'{method}-g4-{outcome["origin"]}-s{seed}-{TRIAL.name}'/str(outcome["commands"])
    summary = read(path/"summary.json")
    assert summary["config"]["source_weights"] == digest(SOURCE/"weights.pt")
    assert summary["config"]["group_plan"] == digest(TRIAL/"registration.json")
    assert summary["weights"] == outcome["weights"] == digest(path/"weights.pt")
    assert summary["groups"] == outcome["planned_groups"] == COUNTS[-1]
    expected = orders[str(seed)][lesson]
    tape = [json.loads(x) for x in (path.parent/"groups.jsonl").read_bytes().splitlines()]
    assert len(tape)==66 and [[t["task"],t["kind"]] for t in tape]==expected
    assert all(len(t["rides"])==4 for t in tape)
    assert sum(x["steps"] for t in tape for x in t["rides"]) == summary["commands"] == outcome["commands"]
    trained = {t["task"] for t in tape if t["kind"]=="miss"}
    preserve = [t["task"] for t in tape if t["kind"]=="won"]
    assert trained <= set(roles) and len(trained)==(33 if lesson=="grow" else 11)
    assert len(set(preserve))==len(preserve)==33 and all(prior[v]["success"] for v in preserve)
    tasks = [*roles,*preserve]
    assert len(set(tasks)) == len(tasks) == 124
    net = policy(path/"weights.pt","cpu")
    root = OUT/key
    files = {}
    stats = defaultdict(Counter)
    details = []
    for i in range(0,len(tasks),20):
        if (HERE/"verified-target.json").exists():
            return None
        file = root/f"{i:04d}.json"
        ids = tasks[i:i+20]
        if not file.exists():
            result = rides(net,[rows[k] for k in ids],0.,SEED)
            checked = [dict(ride=t,task=k,**cycle(rows[k],t)) for k,t in zip(ids,result,strict=True)]
            course.register(file,dict(registration=registry,weights=summary["weights"],checked=checked))
        data = read(file)
        assert data["registration"]==registry and data["weights"]==summary["weights"]
        files[file.name]=digest(file)
        for k,entry in zip(ids,data["checked"],strict=True):
            t = entry["ride"]
            assert entry["task"]==k and t["name"]==rows[k]["name"]==prior[k]["name"]
            assert len(t["commands"])==t["steps"] and t["success"]==(t["status"]=="SUCCESS")
            band = roles.get(k,"preserved")
            before = band in ("within","before")
            after = bool(entry["period"])
            success = t["success"]
            val = dict(maps=1,won=success,repeated=int(after),escaped=int(before and not after),
                introduced=int(not before and after),same=int(prior[k]["commands"]==t["commands"]),
                changed_outcome=int(prior[k]["status"]!=t["status"]),steps=t["steps"],reward=t["actual_return"])
            for part in [band,"all"] + (["failed","trained" if k in trained else "not_trained"] if k in roles else []):
                stats[part].update(val)
            details.append(dict(task=k,role=band,trained=k in trained or k in preserve,period=entry["period"],success=success))
    assert [stats[k]["maps"] for k in ("within","before","plain","failed","preserved")]==[11,22,58,91,33]
    print(key,*(stats[k]["won"] for k in ("within","before","plain","trained","preserved")),
        stats["failed"]["repeated"],stats["failed"]["escaped"],stats["failed"]["introduced"],flush=True)
    course.register(root/"result.json",dict(files=files,registration=registry,weights=summary["weights"],
        groups=digest(path.parent/"groups.jsonl"),summary=digest(path/"summary.json"),stats=stats,details=details))
    return key,dict(digest=digest(root/"result.json"),stats=stats)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    report = read(TRIAL/"complete.json")
    assert report["registration"]==digest(TRIAL/"registration.json")
    selected,within,before,plain = prepare()
    _,native,tapes,_ = rows_of(0)
    rows = {r["task_id"]:r for r in native}
    prior = {r["task_id"]:t for r,t in zip(native,tapes,strict=True)}
    roles = {p["task_id"]:k for k,items in (("within",within),("before",before),("plain",plain)) for p in items}
    assert set(roles)==set(selected["all"]) and all(not prior[k]["success"] for k in roles)
    targets = [p for p in report["outcomes"]+report["repeat"] if p["planned_groups"]==COUNTS[-1]]
    assert len(targets)==len(ALG)*len(LESSONS)*len(SEEDS)==16
    orders = read(TRIAL/"orders.json")
    assert read(TRIAL/"registration.json")["orders"]==digest(TRIAL/"orders.json")
    for seed in SEEDS:
        items = orders[str(seed)]
        assert len({tuple(t for t,x in seq if x=="won")for seq in items.values()})==1
        assert items["within"][:22]==items["grow"][:22]
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),
        registration=digest(TRIAL/"registration.json"),report=digest(TRIAL/"complete.json"),source=digest(SOURCE/"weights.pt"),
        code_files={f:digest(HERE/f)for f in ("service_cyclelesson48.py","service_post48.py","retry_candidates.py","service_radial47.py")},
        roles=roles,seeds=SEEDS,scope="Training diagnostic only. 91 previous failures with measured close alternatives, plus the 33 retained train wins sampled by each seed. Full greedy rides and exact public observation cycles after 66 groups. No updates."))
    registry = digest(OUT/"registration.json")
    result = {}
    for point in targets:
        item = audit_branch(point,rows,prior,roles,orders,registry)
        if item is None:return
        key,stats = item
        assert key not in result
        result[key] = stats
    course.register(OUT/"result.json",dict(registration=registry,results=result))


if __name__=="__main__":
    main()
