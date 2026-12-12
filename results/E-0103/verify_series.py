"""Раздельная сверка оценочных поездок, накопительных бюджетов и физических учебных команд."""
import argparse
from collections import Counter, defaultdict
import json

from family_report import detour_tasks, observed_ladder_tasks, service_goal_tasks, side_passage_tasks, sha
from protocol import DEV, HERE, course, digest, read
from runtime import qualify

EXTRA={"service-bridge","obstacle-bridge"}


def released(folder):
    return {row["task_id"]:row for group in read(folder).values() for row in group}


def evaluate(folder,summary,ids,stage_rows=None):
    weights=sha(folder/"weights.pt")
    if weights!=summary["weights"]:
        raise ValueError(f"Wrong weights in {folder}")
    for split,names in ids.items():
        plan=read(folder/split/"plan.json")
        records=read(folder/split/"rides.json")
        if not (plan["greedy"] and plan["weights"]==weights and set(plan["ids"])==names
                and len(records)==len(names)==len(plan["ids"])==100 and {r["name"] for r in records}==names):
            raise ValueError(f"Invalid evaluation plan or coverage in {folder}/{split}")
        if any(r["success"]!=(r["status"]=="SUCCESS") or len(r["commands"])!=r["steps"] for r in records):
            raise ValueError(f"Inconsistent ride in {folder}/{split}")
        if split=="stage":
            if stage_rows is None:
                stage_rows={r["name"]:r for r in course.bank("stage")}
            skills=[0]*6
            for ride in records:
                row=stage_rows[ride["name"]]
                passed=qualify(ride,row)
                if ride["stage"]!=row["stage"] or ride["qualified"]!=passed:
                    raise ValueError(f"Invalid stage or qualification for {ride['name']} in {folder}")
                skills[row["stage"]-1]+=int(passed)
            if skills!=summary["skills"]:
                raise ValueError(f"Wrong skill counts in {folder}")
            score=sum(skills)
        else:
            score=sum(r["status"]=="SUCCESS" for r in records)
        if score!=summary[split]:
            raise ValueError(f"Wrong {split} score in {folder}")
    return weights


def interruption_tail():
    record=read(HERE/"recovery-distance-20261211/replica-registration.json")
    branch=HERE/"runs"/record["original_branch"]
    point=read(branch/str(max(record["original_credits"]))/"summary.json")
    totals=Counter()
    previous=point["commands"]
    with (branch/"groups.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row=json.loads(line)
            if row["group"]<=point["groups"]:
                continue
            commands=sum(len(ride["commands"]) for ride in row["rides"])
            assert row["commands"]==previous+commands
            assert all("train" in ride["name"] and ride["steps"]==len(ride["commands"]) for ride in row["rides"])
            totals.update(commands=commands,rides=len(row["rides"]),groups=1)
            previous=row["commands"]
    assert previous==record["loss_of_state_after_commands"] and totals["groups"]>0
    totals["updates"]=row["updates"]-point["updates"]
    return totals


def verify(phase):
    included=None
    if phase in ("through-mean","through-decision","through-expanded","through-leader-family"):
        if phase=="through-leader-family":
            outcome=read(HERE/"leader-family/complete.json")["outcomes"][-1]
            last_folder=(f"runs/{outcome['method']}-g{outcome['group']}-{outcome['origin']}-s{outcome['seed']}-"
                         f"{outcome['sampler']}/{outcome['budget']}")
        elif phase=="through-expanded":
            outcome=read(HERE/"expanded-elite/complete.json")["outcomes"][-1]
            last_folder=f"runs/grpo-g4-{outcome['origin']}-s95002-elite-transfer/{outcome['budget']}"
        elif phase=="through-decision":
            outcome=read(HERE/"action-returns/complete.json")["points"][-1]
            last_folder=f"runs/grpo-g32-grpo-s{outcome['seed']}-{outcome['variant']}/{outcome['budget']}"
        else:
            outcome=read(HERE/"mean-transfer/complete.json")["outcomes"][-1]
            last_folder=None
        included=set()
        with (HERE/"events.jsonl").open(encoding="utf-8") as file:
            for line in file:
                item=json.loads(line)
                if item["event"]=="measured":
                    included.add(item["folder"])
                    if item["weights"]==outcome["weights"] and (last_folder is None or item["folder"]==last_folder):
                        break
            else:
                raise ValueError(f"Missing closing measured event for {phase}")
    if phase=="extension":
        assert (HERE/"extension-complete.json").exists()
    if phase=="distance":
        assert (HERE/"family-frontier/complete.json").exists()
    stage_rows={r["name"]:r for r in course.bank("stage")}
    ids={"dev":{r["name"] for r in course.assess_rows("dev")},"stage":set(stage_rows)}
    assert ids["dev"].isdisjoint(ids["stage"]) and digest(DEV)==read(HERE/"data-check.json")["dev"]
    base=released(HERE/"train-pools.json")
    supplement={}
    branches=defaultdict(list)
    for file in sorted((HERE/"runs").glob("*/*/summary.json")):
        if included is not None and file.parent.relative_to(HERE).as_posix() not in included:
            continue
        s=read(file)
        if phase=="extension" and "family_bank" in s["config"]:
            continue
        if phase=="distance" and s["config"].get("course") not in ("family-frontier","family-fixed"):
            continue
        evaluate(file.parent,s,ids,stage_rows)
        branches[file.parent.parent].append(s)
    results=[]
    costs=Counter()
    for parent,measurements in branches.items():
        measurements.sort(key=lambda s:s["config"]["budget"])
        ceiling=measurements[-1]
        c=ceiling["config"]
        variant=c.get("course")
        pools=[variant] if variant in EXTRA else []
        if "family_bank" in c:
            pools.append("family-frontier")
        if "rotation_bank" in c:
            pools.append("direction-course")
        if "endpoint_bank" in c:
            assert digest(HERE/"endpoint-course/train.json")==c["endpoint_bank"]
            pools.append("endpoint-course")
        if "achieved_bank" in c:
            assert digest(HERE/"achieved-goals/train.json")==c["achieved_bank"]
            pools.append("achieved-goals")
        if "long_achieved_bank" in c:
            assert digest(HERE/"long-achieved/train.json")==c["long_achieved_bank"]
            pools.append("long-achieved")
        allowed=base.copy()
        if "side_passage_bank" in c:
            key=("side-passages",c["side_passage_bank"])
            if key not in supplement:
                supplement[key]={r["task_id"]:r for group in side_passage_tasks(key[1]).values() for r in group}
            allowed.update(supplement[key])
        if "observed_ladder_bank" in c:
            key=("observed-ladder",c["observed_ladder_bank"])
            if key not in supplement:
                supplement[key]={r["task_id"]:r for group in observed_ladder_tasks(c["observed_ladder_bank"]).values() for r in group}
            allowed.update(supplement[key])
        if "service_goal_bank" in c:
            key=("service-goals",c["service_goal_bank"])
            if key not in supplement:
                supplement[key]={r["task_id"]:r for group in service_goal_tasks(c["service_goal_bank"]).values() for r in group}
            allowed.update(supplement[key])
        if "detour_bank" in c:
            key=("detour",c["detour_bank"])
            if key not in supplement:
                supplement[key]={r["task_id"]:r for group in detour_tasks(c["detour_bank"]).values() for r in group}
            allowed.update(supplement[key])
        for extra in pools:
            if extra not in supplement:
                supplement[extra]=released(HERE/extra/"train.json")
            allowed.update(supplement[extra])
        budget_index=0
        commands=rides=updates=0
        with (parent/"groups.jsonl").open(encoding="utf-8") as stream:
            for number,line in enumerate(stream,1):
                entry=json.loads(line)
                data=entry["rides"]
                assert entry["group"]==number and len(data)==c["group"]
                assert entry["task"] in allowed and entry["updates"]>=updates
                row=allowed[entry["task"]]
                returns=[]
                for r in data:
                    assert "train" in r["name"] and r["name"] not in ids["dev"]|ids["stage"]
                    assert r["shortest"]==row["feasible_length"]
                    assert r["steps"]==len(r["commands"]) and not set(r["commands"]).difference("01234567")
                    assert r["success"]==(r["status"]=="SUCCESS") and r["reward"]=="log-linear-exp"
                    expected=1-course.previous.excess_penalty(r["steps"],r["shortest"]) if r["success"] else 0.
                    assert abs(expected-r["actual_return"])<1e-8
                    returns.append(r["actual_return"])
                    commands+=r["steps"]
                    rides+=1
                wins=sum(x>0 for x in returns)
                assert entry["wins"]==wins and entry["varying"]==(min(returns)!=max(returns))
                assert entry["accepted"]==(c["method"]!="dapo" or 0<wins<len(data))
                assert commands==entry["commands"]
                updates=entry["updates"]
                while budget_index<len(measurements) and commands>=measurements[budget_index]["config"]["budget"]:
                    s=measurements[budget_index]
                    assert commands==s["commands"] and updates==s["updates"] and number==s["groups"]
                    results.append(dict(branch=parent.name,budget=s["config"]["budget"],dev=s["dev"],stage=s["stage"],
                                        commands=commands,updates=updates,rides=rides,weights=s["weights"]))
                    budget_index+=1
                if budget_index==len(measurements):
                    break
        assert budget_index==len(measurements)
        costs.update(commands=commands,rides=rides,updates=updates)
    winner=max(r["dev"] for r in results)
    out=dict(phase=phase,branches=len(branches),snapshots=len(results),confirmed_by_tapes=winner,
        peak_snapshots=[r for r in results if r["dev"]==winner],unique_training_cost=costs,
        dev_episodes=100*len(results),stage_episodes=100*len(results),dev_sha=digest(DEV),results=results)
    if included is not None:
        assert len(results)==len(included)
        out["last_weights"]=outcome["weights"]
    if phase in ("through-mean","through-decision","through-expanded","through-leader-family","complete"):
        extra=interruption_tail()
        out["interrupted_after_last_frozen_snapshot"]=extra
        out["physical_training_including_interruption"]={k:costs[k]+extra[k] for k in ("commands","updates","rides")}
    course.register(HERE/(phase+"-verification.json"),out)
    print({k:v for k,v in out.items() if k not in ("results","peak_snapshots")},flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["extension","distance","through-mean","through-decision","through-expanded","through-leader-family","complete"])
    verify(parser.parse_args().phase)
