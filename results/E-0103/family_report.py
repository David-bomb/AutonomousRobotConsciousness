"""Пересчёт лент и компактное представление результатов семейства GRPO в E-0103."""
import hashlib
import json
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


def audit(folder, summary=None):
    if summary is None:
        summary = read(folder/"summary.json")
    config = summary["config"]
    counts = Counter()
    types = {}
    tasks = set()
    geometry = set()
    positive = []
    data = read(HERE/"train-pools.json")
    if config.get("course") in ("service-bridge","obstacle-bridge"):
        data.update(read(HERE/config["course"]/"train.json"))
    if "family_bank" in config:
        family_bank=HERE/"family-frontier/train.json"
        assert sha(family_bank)==config["family_bank"]
        data.update(read(family_bank))
    if "rotation_bank" in config:
        rotation_bank=HERE/"direction-course/train.json"
        assert sha(rotation_bank)==config["rotation_bank"]
        data.update(read(rotation_bank))
    if "endpoint_bank" in config:
        endpoint_bank=HERE/"endpoint-course/train.json"
        assert sha(endpoint_bank)==config["endpoint_bank"]
        data.update(read(endpoint_bank))
    if "achieved_bank" in config:
        achieved=HERE/"achieved-goals/train.json"
        assert sha(achieved)==config["achieved_bank"]
        data.update({"achieved-"+k:v for k,v in read(achieved).items()})
    if "long_achieved_bank" in config:
        longer=HERE/"long-achieved/train.json"
        assert sha(longer)==config["long_achieved_bank"]
        data.update({"reached-"+k:v for k,v in read(longer).items()})
    if "detour_bank" in config:
        data.update(detour_tasks(config["detour_bank"]))
    if "service_goal_bank" in config:
        data.update(service_goal_tasks(config["service_goal_bank"]))
    if "observed_ladder_bank" in config:
        data.update(observed_ladder_tasks(config["observed_ladder_bank"]))
    if "side_passage_bank" in config:
        data.update(side_passage_tasks(config["side_passage_bank"]))
    if "supplements" in config and "pair-short" not in data:
        from service_short_reference import BASE, SHORT, decks, pack
        if config["supplements"] != {"short":sha(SHORT/"train.json"), "long":sha(BASE/"train.json")}:
            raise ValueError("Changed supplementary training maps")
        data.update({"pair-"+mode:pack(rows) for mode, rows in decks("train").items()})
    grids = {r["task_id"]:r["grid"] for pool in data.values() for r in pool}
    with (folder.parent/"groups.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream,1):
            g = json.loads(line)
            rides = g["rides"]
            assert len(rides)==config["group"] and i==g["group"]
            if g["task"] not in tasks:
                tasks.add(g["task"])
                geometry.add(shape(grids[g["task"]]))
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
                assert r["success"] == (r["status"]=="SUCCESS") and r["steps"] == len(r["commands"])
                assert bool(r["actual_return"]) == bool(r["success"])
                if r["success"]:
                    assert .85-1e-8 <= r["actual_return"] <= 1 and r["steps"] >= r["shortest"]
                    positive.append(r["actual_return"])
                if not g["accepted"]:
                    counts["rejected_commands"] += r["steps"]
                counts["commands"] += r["steps"]
                counts["rides"] += 1
                counts["wins"] += r["success"]
            assert counts["commands"] == g["commands"]
            if counts["commands"] >= config["budget"]:
                break
    assert counts["commands"] == summary["commands"] and counts["groups"] == summary["groups"]
    assert g["updates"] == summary["updates"]
    stage = read(folder/"stage/rides.json")
    dev = read(folder/"dev/rides.json")
    base = HERE/"baselines"/f"{config['origin']}-{config['seed']}"
    def winners(rows):
        return {r["name"] for r in rows if r["status"]=="SUCCESS"}
    old = winners(read(base/"dev/rides.json"))
    new = winners(dev)
    assert len(dev)==len(stage)==len({r["name"] for r in dev})==100
    assert new=={r["name"] for r in dev if r["success"]}
    assert len(new)==summary["dev"] and sum(r["qualified"] for r in stage)==summary["stage"]
    assert sha(folder/"weights.pt")==summary["weights"]
    report = dict(train=counts, distinct_tasks=len(tasks), distinct_geometries=len(geometry), by_pool=types,
                  mean_positive_return=statistics.mean(positive) if positive else None,
                  new=sorted(new-old), lost=sorted(old-new), stages=summary["skills"],
                  dev_failures=Counter(r["status"] for r in dev if not r["success"]))
    path = folder / "tape-audit.json"
    if path.exists():
        assert read(path)==report
    else:
        temp=path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(report,indent=2),encoding="utf-8")
        temp.replace(path)
    return report


def check_block(folder, summary):
    """Check the new tape before releasing its summary to the selection queue."""
    audit(folder, summary)
    reward_profile(folder, summary, folder/"reward-profile.json")


def publish():
    # Under the dispatcher the parent publishes after receiving the phase receipt.
    if os.environ.get("E0103_PHASE_REPORT") == "defer":
        return
    folders = sorted((HERE/"runs").glob("*/*/summary.json"), key=lambda p:p.stat().st_mtime)
    header = ["# E-0103. Результаты замороженных снимков", "",
              "Dev — число финишей на 100 картах E-0018. Ступени — зачёт на 16/16/18/20/20/10 картах E-0095. Приобретённые и потерянные финиши считаются относительно начальных весов этой же ветви.", "",
              "| Метод | G | Старт | Курс | Seed | Команды | Dev | Приобретено / потеряно | Ступени | Группы с разбросом награды | Ленты |",
              "|---|---:|---|---|---:|---:|---:|---|---|---|---|"]
    for path in folders:
        s = read(path)
        c = s["config"]
        a = audit(path.parent) if not (path.parent/"tape-audit.json").exists() else read(path.parent/"tape-audit.json")
        rewards = path.parent/"reward-profile.json"
        if not rewards.exists():
            reward_profile(path.parent,s,rewards)
        t = a["train"]
        link = path.parent.relative_to(HERE).as_posix()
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
