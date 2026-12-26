"""Раздельная сверка оценочных поездок, накопительных бюджетов и физических учебных команд."""
import argparse
from collections import Counter, defaultdict
import json

from family_report import (training_rows, detour_tasks, service_goal_tasks, observed_ladder_tasks,
                           side_passage_tasks, sha)
from protocol import DEV, HERE, course, digest, read
from runtime import qualify
from tape_checks import check_ride, check_group


def verified_records(folder,split,rows,summary,*,replay=False):
    """Recount both cohorts for reports. Physical replay is performed in evaluate()."""
    if split not in {"dev","stage"}:
        raise ValueError(f"Unexpected split: {split}")
    plan=read(folder/split/"plan.json")
    records=read(folder/split/"rides.json")
    if not (plan["greedy"] is True and plan["weights"]==summary["weights"]
            and set(plan["ids"])==rows.keys() and len(records)==len(rows)==len(plan["ids"])==100
            and {r["name"] for r in records}==rows.keys()):
        raise ValueError(f"Invalid evaluation plan or coverage in {folder}/{split}")
    if any(r["success"]!=(r["status"]=="SUCCESS") or len(r["commands"])!=r["steps"]
           or not r["commands"] or set(r["commands"])-set("01234567")
           or r["status"] not in {"SUCCESS","EMPTY","BROKEN","LIMIT"} for r in records):
        raise ValueError(f"Inconsistent ride in {folder}/{split}")
    if replay:
        for record in records:
            check_ride(record,rows[record["name"]])
    if split=="stage":
        skills=[0]*6
        for ride in records:
            row=rows[ride["name"]]
            passed=qualify(ride,row)
            if ride["stage"]!=row["stage"] or ride["qualified"]!=passed:
                raise ValueError(f"Invalid stage or qualification for {ride['name']} in {folder}")
            skills[row["stage"]-1]+=int(passed)
        if skills!=summary["skills"]:
            raise ValueError(f"Wrong skill counts in {folder}")
        score=sum(skills)
    else:
        status=Counter(r["status"] for r in records)
        if status!=summary["dev_status"]:
            raise ValueError(f"Wrong dev status counts in {folder}")
        score=status["SUCCESS"]
    if score!=summary[split]:
        raise ValueError(f"Wrong {split} score in {folder}")
    return records


def evaluate(folder,summary,ids,stage_rows=None):
    weights=sha(folder/"weights.pt")
    if weights!=summary["weights"]:
        raise ValueError(f"Wrong weights in {folder}")
    for split,names in ids.items():
        if split not in {"dev","stage"}:
            raise ValueError(f"Unexpected split: {split}")
        bank=course.assess_rows("dev") if split=="dev" else course.bank("stage")
        rows={r["name"]:r for r in bank}
        if len(bank)!=100 or rows.keys()!=names or (split=="stage" and stage_rows is not None and rows!=stage_rows):
            raise ValueError(f"Wrong evaluation cohort for {split}")
        verified_records(folder,split,rows,summary,replay=True)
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


def frozen_scope(phase):
    """Use only the frozen branch/budget keys. All measurements are recomputed."""
    path=HERE/(phase+"-verification.json")
    if digest(path)!=read(HERE/"phase-code-revision.json")["cuts"][phase]:
        raise ValueError(f"Historical {phase} receipt changed")
    entries=read(path)["results"]
    keys={f"runs/{item['branch']}/{item['budget']}" for item in entries}
    if not keys or len(keys)!=len(entries):
        raise ValueError("Invalid historical checkpoint list")
    return keys


def verify(phase):
    included=frozen_scope(phase) if phase in ("extension","distance") else None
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
    training_banks={}
    branches=defaultdict(list)
    for file in sorted((HERE/"runs").glob("*/*/summary.json")):
        if included is not None and file.parent.relative_to(HERE).as_posix() not in included:
            continue
        s=read(file)
        evaluate(file.parent,s,ids,stage_rows)
        branches[file.parent.parent].append(s)
    results=[]
    costs=Counter()
    for parent,measurements in branches.items():
        measurements.sort(key=lambda s:s["config"]["budget"])
        ceiling=measurements[-1]
        c=ceiling["config"]
        allowed=training_rows(c,training_banks)
        budget_index=0
        commands=rides=updates=0
        with (parent/"groups.jsonl").open(encoding="utf-8") as stream:
            for number,line in enumerate(stream,1):
                entry=json.loads(line)
                data=entry["rides"]
                check_group(entry,allowed[entry["task"]],c,number,updates)
                if any(r["name"] in ids["dev"] or r["name"] in ids["stage"] for r in data):
                    raise ValueError("Evaluation map in training")
                commands+=sum(r["steps"] for r in data)
                rides+=len(data)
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
        if len(results)!=len(included):
            raise ValueError(f"Missing frozen measurement for {phase}")
        if phase.startswith("through-"):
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
