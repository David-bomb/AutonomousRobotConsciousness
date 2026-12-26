"""Пересчёт лент и компактное представление результатов семейства GRPO в E-0103."""
import hashlib
import json
import journal_io
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARD = HERE.parents[1] / "docs/experiments"
sys.path.insert(0,str(HERE.parent/"E-0018/audit"))
from audit_splits import shape


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detour_tasks(expected):
    source=HERE/"detour-varied-goals/train.json"
    assert sha(source)==expected
    return {"detour-"+band:rows for band,rows in read(source).items()}


def service_goal_tasks(expected):
    source=HERE/"service-goal-holdout/train.json"
    assert sha(source)==expected
    return {"service-goal-"+band:rows for band,rows in read(source).items()}


def observed_ladder_tasks(expected):
    source=HERE/"observed-finish-ladders/train.json"
    assert sha(source)==expected
    return {"ladder-"+band:rows for band,rows in read(source).items()}


def side_passage_tasks(expected):
    source=HERE/"observed-side-passages/train-bank.json"
    assert sha(source)==expected
    return {"side-"+band:rows for band,rows in read(source).items()}


def training_rows(config, cache=None):
    """Use the same registered train banks for one block and the full series."""
    if cache is None:
        cache={}
    rows={}
    def include(key, load):
        if key not in cache:
            cache[key]={r["task_id"]:r for pool in load().values() for r in pool}
        rows.update(cache[key])

    include("base",lambda:read(HERE/"train-pools.json"))
    course=config.get("course")
    if course in ("service-bridge","obstacle-bridge"):
        include(course,lambda:read(HERE/course/"train.json"))
    for key,folder in (("family_bank","family-frontier"),("rotation_bank","direction-course"),
                       ("endpoint_bank","endpoint-course"),("achieved_bank","achieved-goals"),
                       ("long_achieved_bank","long-achieved")):
        if key in config:
            def load(path=HERE/folder/"train.json", expected=config[key]):
                if sha(path)!=expected:
                    raise ValueError(f"Changed training bank: {path}")
                return read(path)
            include((key,config[key]),load)
    for key,loader in (("detour_bank",detour_tasks),("service_goal_bank",service_goal_tasks),
                       ("observed_ladder_bank",observed_ladder_tasks),("side_passage_bank",side_passage_tasks)):
        if key in config:
            include((key,config[key]),lambda:loader(config[key]))
    if "supplements" in config:
        from service_short_reference import BASE, SHORT, decks, pack
        if config["supplements"] != {"short":sha(SHORT/"train.json"), "long":sha(BASE/"train.json")}:
            raise ValueError("Changed supplementary training maps")
        include(("supplements",*sorted(config["supplements"].items())),
                lambda:{mode:pack(bank) for mode,bank in decks("train").items()})
    return rows


def audit(folder, summary=None):
    if summary is None:
        summary = read(folder/"summary.json")
    config = summary["config"]
    counts = Counter()
    types = {}
    tasks = set()
    geometry = set()
    positive = []
    from tape_checks import check_group
    rows = training_rows(config)
    updates = 0
    with (folder.parent/"groups.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream,1):
            g = json.loads(line)
            rides = g["rides"]
            row = rows[g["task"]]
            check_group(g,row,config,i,updates)
            updates = g["updates"]
            if g["task"] not in tasks:
                tasks.add(g["task"])
                geometry.add(shape(row["grid"]))
            counts["groups"] += 1
            counts["accepted"] += g["accepted"]
            counts["varied"] += g["varying"]
            counts["zero_finish_groups"] += g["wins"]==0
            c = types.setdefault(g["kind"],Counter())
            c["groups"] += 1
            c["varied"] += g["varying"]
            c["wins"] += g["wins"]
            c["rides"] += len(rides)
            for r in rides:
                if r["success"]:
                    positive.append(r["actual_return"])
                if not g["accepted"]:
                    counts["rejected_commands"] += r["steps"]
                counts["commands"] += r["steps"]
                counts["rides"] += 1
                counts["wins"] += r["success"]
            if counts["commands"] != g["commands"]:
                raise ValueError(f"Wrong command count at group {i}")
            if counts["commands"] >= config["budget"]:
                break
    if (counts["commands"]<config["budget"] or counts["commands"]!=summary["commands"]
            or counts["groups"]!=summary["groups"] or updates!=summary["updates"]
            or config.get("planned_groups",counts["groups"])!=counts["groups"]):
        raise ValueError(f"Incomplete or inconsistent training tape in {folder}")
    base = HERE/"baselines"/f"{config['origin']}-{config['seed']}"
    dev_rows,stage_rows=cohorts()
    old=dev_outcomes(base,dev_rows,read(base/"summary.json"))
    new=dev_outcomes(folder,dev_rows,summary)
    from verify_series import verified_records
    verified_records(folder,"stage",stage_rows,summary)
    report = dict(train=counts, distinct_tasks=len(tasks), distinct_geometries=len(geometry), by_pool=types,
                  mean_positive_return=statistics.mean(positive) if positive else None,
                  new=sorted(new-old), lost=sorted(old-new), stages=summary["skills"],
                  dev_failures={k:v for k,v in summary["dev_status"].items() if k!="SUCCESS" and v})
    path = folder / "tape-audit.json"
    if path.exists():
        if read(path)!=report:
            raise ValueError(f"Cached audit differs from the tapes at {folder}")
    else:
        temp=path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(report,indent=2),encoding="utf-8")
        temp.replace(path)
    return report


def check_block(folder, summary):
    """Check the new tape before releasing its summary to the selection queue."""
    audit(folder, summary)
    reward_profile(folder, summary, folder/"reward-profile.json")


def cohorts():
    from protocol import course
    dev={r["name"]:r for r in course.assess_rows("dev")}
    stage={r["name"]:r for r in course.bank("stage")}
    if len(dev)!=100 or len(stage)!=100 or not dev.keys().isdisjoint(stage):
        raise ValueError("Wrong dev or stage cohort")
    return dev,stage


def dev_outcomes(folder,rows,summary):
    from verify_series import verified_records
    if sha(folder/"weights.pt")!=summary["weights"]:
        raise ValueError(f"Wrong weights in {folder}")
    records=verified_records(folder,"dev",rows,summary)
    return {r["name"] for r in records if r["status"]=="SUCCESS"}


def group_prefixes(branch,limits,size):
    """Derive the published counters once per branch, even when budgets overlap."""
    result={}
    commands=varied=0
    for n,group in enumerate(journal_io.rows(branch/"groups.jsonl"),1):
        rides=group["rides"]
        varying=len({r["actual_return"] for r in rides})>1
        commands+=sum(len(r["commands"]) for r in rides)
        if (n!=group["group"] or len(rides)!=size or commands!=group["commands"]
                or any(r["steps"]!=len(r["commands"]) for r in rides)
                or varying is not group["varying"]):
            raise ValueError(f"Invalid training tape for {branch} at group {n}")
        varied+=int(varying)
        if n in limits:
            result[n]=(commands,varied)
            if len(result)==len(limits):
                return result
    raise ValueError(f"Incomplete training tape at {branch}")


def publish():
    # Under the dispatcher the parent publishes after receiving the phase receipt.
    if os.environ.get("E0103_PHASE_REPORT") == "defer":
        return
    folders = sorted((HERE/"runs").glob("*/*/summary.json"), key=lambda p:p.stat().st_mtime)
    events=journal_io.measurements(HERE/"events.jsonl",{"measured"})
    if {p.parent.relative_to(HERE).as_posix() for p in folders}!=events.keys():
        raise ValueError("Published snapshots and measurement ledger differ")
    header = ["# E-0103. Результаты замороженных снимков", "",
              "Dev — число финишей на 100 картах E-0018. Ступени — зачёт на 16/16/18/20/20/10 картах E-0095. Приобретённые и потерянные финиши считаются относительно начальных весов этой же ветви.", "",
              "| Метод | G | Старт | Курс | Seed | Команды | Dev | Приобретено / потеряно | Ступени | Группы с разбросом награды | Ленты |",
              "|---|---:|---|---|---:|---:|---:|---|---|---|---|"]
    from verify_series import verified_records
    dev_rows,stage_rows=cohorts()
    baselines={}
    prefixes={}
    limits={}
    for key,summary in events.items():
        limits.setdefault((HERE/key).parent,set()).add(summary.get("groups"))
    for path in folders:
        s = read(path)
        key=path.parent.relative_to(HERE).as_posix()
        if events[key]!=s:
            raise ValueError(f"Summary differs from the measured event for {key}")
        c = s["config"]
        a = audit(path.parent) if not (path.parent/"tape-audit.json").exists() else read(path.parent/"tape-audit.json")
        t = a["train"]
        if (t["commands"]!=s["commands"] or t["groups"]!=s["groups"] or a["stages"]!=s["skills"]
                or a["dev_failures"]!={k:v for k,v in s["dev_status"].items() if k!="SUCCESS" and v}):
            raise ValueError(f"Cached audit disagrees with the measurement for {key}")
        base=HERE/"baselines"/f"{c['origin']}-{c['seed']}"
        if base not in baselines:
            baselines[base]=dev_outcomes(base,dev_rows,read(base/"summary.json"))
        old=baselines[base]
        new=dev_outcomes(path.parent,dev_rows,s)
        verified_records(path.parent,"stage",stage_rows,s)
        branch=path.parent.parent
        if branch not in prefixes:
            prefixes[branch]=group_prefixes(branch,limits[branch],c["group"])
        if (a["new"]!=sorted(new-old) or a["lost"]!=sorted(old-new)
                or prefixes[branch][s["groups"]]!=(s["commands"],t["varied"])):
            raise ValueError(f"Published columns differ from the raw tapes for {key}")
        rewards = path.parent/"reward-profile.json"
        if not rewards.exists():
            reward_profile(path.parent,s,rewards)
        link = key
        header.append(f"| {c['method'].upper()} | {c['group']} | {c['origin']} | {c.get('course','основной')} | {c['seed']} | {s['commands']} | {s['dev']}/100 | +{len(a['new'])} / −{len(a['lost'])} | {' / '.join(map(str,s['skills']))} | {t['varied']}/{t['groups']} | [Сводка и контроль](../../results/E-0103/{link}/tape-audit.json) · [Заезды](../../results/E-0103/{link}/dev/rides.json) |")
    out = CARD / "E-0103-blocks.md"
    temp = out.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text("\n".join(header)+"\n",encoding="utf-8")
    temp.replace(out)
    print("verified blocks",len(folders))


def reward_profile(folder,s,path):
    quarters=[Counter() for _ in range(4)]
    successful_returns=[]
    excess=[]
    steps=0
    with (folder.parent/"groups.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            g=json.loads(line)
            for ride in g["rides"]:
                period=quarters[min(3,steps*4//s["commands"])]
                steps+=ride["steps"]
                period["rides"]+=1
                period["wins"]+=ride["success"]
                period["total_return"]+=ride["actual_return"]
                if ride["success"]:
                    successful_returns.append(ride["actual_return"])
                    excess.append(ride["steps"]-ride["shortest"])
                    period["at_cap"]+=ride["penalty"]>=.15-1e-8
                    period["shortest"]+=ride["steps"]==ride["shortest"]
            if steps>=s["commands"]:
                break
    assert steps==s["commands"]
    def summary(values):
        if not values:
            return None
        values=sorted(values)
        return dict(min=values[0],median=statistics.median(values),p90=values[(9*len(values)-1)//10],max=values[-1])
    profile=dict(quarters_by_commands=quarters,successful_return=summary(successful_returns),excess_moves_among_wins=summary(excess))
    temporary=path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(profile,indent=2),encoding="utf-8")
    temporary.replace(path)


if __name__=="__main__":
    if sys.argv[1:] == ["--follow"]:
        while True:
            heartbeat = max([p.stat().st_mtime for p in (HERE/"runs").glob("*/progress.json")] +
                            [(HERE/"events.jsonl").stat().st_mtime])
            if ((HERE/"primary-complete.json").exists() or (HERE/"verified-target.json").exists()
                    or time.time()-heartbeat > 900):
                publish()
                break
            time.sleep(20)
    else:
        publish()
