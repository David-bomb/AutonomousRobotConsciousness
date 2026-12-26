"""Учебные поездки и отбор по отдельным валидационным картам."""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E100 = HERE.parent/"E-0100"
sys.path.insert(0,str(E100))
from open_stage import TraceLearner, previous, trainer, torch, learning, digest, read, save, lines
from block_restore import (restore_tape, resume_block, check_records, checked_summary, archive_digest,
                           initial_weights, donor_state, check_candidate,
                           require_plan, replay_record)
from common import SIZES, VALID_HASH, append
from maze.grid import wave
from runtime import Ride, bank, passed, assess_rows, summarize
from sampling import RetryDeck
from route_length import shortest_finish

START = E100/"block-006"
METHODS = ("sarsa","ppo","grpo","reinforce","q")
RATES = {"normal":.0003,"low":.0001}
BUDGET = 8192
BASE_SEED = 101001


def phase_sources(file, amendment=None):
    """Apply exact source substitutions in memory. The admitted file remains immutable."""
    root = file.parent.parent
    if amendment is None:
        amendment = read(root/"phase-code-revision.json")
    pins = {**amendment["parents"], **amendment["registrations"]}
    if digest(file) != pins.get(file.parent.name):
        raise ValueError(f"Changed original phase registration: {file}")
    spec = read(file)
    for name, change in amendment["code"].items():
        if Path(name).name != name or digest(root/name) != change["after"]:
            raise ValueError(f"Unregistered code revision: {name}")
        if spec["driver"] == change["before"]:
            spec["driver"] = change["after"]
        if name in spec["code"]:
            if spec["code"][name] != change["before"]:
                raise ValueError(f"Unexpected predecessor: {name}")
            spec["code"][name] = change["after"]
    return spec


def linked_registration(file, root, receipt):
    """Only substitute the named source digests for this exact archived request."""
    if not file.is_file() or digest(file)!=receipt["sha256"]:
        raise ValueError(f"Archived registration changed: {file}")
    spec=read(file)
    for field,source in receipt["fields"].items():
        name=source["file"]
        if Path(name).name!=name or digest(root/name)!=source["active"]:
            raise ValueError(f"Unexpected source revision: {name}")
        top,sep,key=field.partition(".")
        if sep:
            spec[top][key]=source["active"]
        else:
            spec[top]=source["active"]
    return spec


def register(file, data):
    value = json.loads(json.dumps(data))
    root=HERE.parent/"E-0103"
    if file.name in ("registration.json","check.json","training-registration.json") and file.is_relative_to(root):
        revision=read(root/"phase-code-revision.json")
        receipt=revision.get("linked_registrations",{}).get(file.relative_to(root).as_posix())
        if receipt is not None:
            if value!=linked_registration(file,root,receipt):
                raise ValueError(f"Changed registration: {file}")
            return
    if file.name == "registration.json" and file.exists():
        revision = file.parent.parent/"phase-code-revision.json"
        if revision.is_file():
            amendment = read(revision)
            if file.parent.name in amendment["registrations"]:
                if value != phase_sources(file, amendment):
                    raise ValueError(f"Phase settings differ from the registered revision: {file}")
                return
    if file.exists():
        stored=read(file)
        if stored!=value or (file.name=="nominations.json"
                             and list(stored.get("nominees",{}))!=list(value.get("nominees",{}))):
            raise ValueError(f"Changed registration: {file}")
        return
    previous.checked_save(file, value)


def note(folder, label, info):
    append(HERE/"events.jsonl",dict(folder=folder.relative_to(HERE).as_posix(),event=label,**info))


def locate(grid, symbol):
    return next((row.index(symbol),y) for y,row in enumerate(grid) if symbol in row)


def enriched(row):
    if "shortest" in row:
        return row
    grid=tuple(row["grid"])
    finish=locate(grid,"B")
    length=next(d for p,d,_ in wave(grid,[locate(grid,"A")]) if p==finish)
    return dict(row,shortest=length)


def short_parent(name):
    parent, sep, radius = name.rpartition("-short")
    return parent if sep and radius.isdecimal() else None


def navigation_task(row):
    """Drop parent skill labels on moved starts, including frozen E-0102 rows."""
    parent = row.get("parent")
    if not parent or parent != short_parent(row["name"]):
        return row
    task = dict(row, exercise="short_navigation")
    for key in ("stage", "group", "required", "junction", "arm_delta", "tier",
                "near", "form", "bypass_direction", "generator_services", "geometry"):
        task.pop(key, None)
    return task


class CourseRide(Ride):
    def __init__(self,row,reward=None):
        super().__init__(navigation_task(row))
        self.shortest = shortest_finish(self.env.level, self.env.limit, self.env.health_period)

    def step(self,action):
        reward, done=super().step(action)
        if reward:
            if self.shortest is None or self.env.steps < self.shortest:
                raise ValueError("Successful ride conflicts with feasible route length")
            self.cost=previous.excess_penalty(self.env.steps,self.shortest)
            self.total=reward=1-self.cost
        return reward,done

    def record(self):
        r=super().record()
        r.update(shortest=self.shortest,reward=previous.NAME)
        if self.row.get("exercise")=="short_navigation":
            r["exercise"]="short_navigation"
            r["qualified"]=bool(r["success"])
        elif self.row.get("tier")==1:
            r["qualified"]=bool(r["success"] and r["steps"]==1)
        return r


@lru_cache(maxsize=8192)
def replay(layout, commands):
    # A cache hit requires the very same map, resources, task labels and commands.
    row = json.loads(layout)
    return replay_record(CourseRide(enriched(row)),commands)


def check_ride(record, row, *, training=False, legacy_service=False):
    if training and short_parent(row["name"]) and "exercise" not in record:
        # Old short exercises were evaluated with the original skill labels.
        # Dropping the parent pointer preserves them in this replay only.
        row={k:v for k,v in row.items() if k!="parent"}
    actual = replay(json.dumps(row,sort_keys=True,separators=(",",":")),record["commands"])
    if legacy_service and row.get("stage") in (4,5):
        # E-0102 used an exact service sequence, even on the single-service stages.
        actual=dict(actual,qualified=bool(actual["success"] and actual["services"]==row["required"]))
    if actual != record:
        raise ValueError(f"Saved ride differs from physical replay on {row['name']}")


def short_map(row, seed, radius, *, feasible=True):
    """Same start draw in both arms. Only the feasible arm raises starting stocks."""
    rng=random.Random(f"{seed}/{row['name']}/{radius}")
    grid=tuple(row["grid"])
    a=locate(grid,"A")
    choices=[(p,d) for p,d,_ in wave(grid,[locate(grid,"B")])
             if 1<=d<=radius and grid[p[1]][p[0]]=="."]
    if not choices:
        return None
    farther=[v for v in choices if v[1]>=max(1,radius//2)]
    (x,y),length=rng.choice(farther or choices)
    cells=list(map(list,grid))
    cells[a[1]][a[0]]="."
    cells[y][x]="A"
    # A moved start can be far from the original mandatory service. The short
    # navigation lesson must admit a complete trip at its own starting resources.
    result=dict(row,name=f"{row['name']}-short{radius}",grid=["".join(line) for line in cells],
                shortest=length,parent=row["name"])
    if feasible:
        result.update(fuel=max(row["fuel"],length+1),health=max(row["health"],(length+2)//2))
    return navigation_task(result)


def training_summary(records):
    # A resumed legacy tape can still contain the old labels in its credited prefix.
    short = [r for r in records if short_parent(r["name"])]
    stats = summarize(records)
    if short:
        wins = sum(r["success"] for r in short)
        others = stats["qualified"] - sum(r["qualified"] for r in short)
        stats["qualified"] = others + wins
        stats["short_navigation"] = dict(episodes=len(short), finishes=wins,
            shortest_finishes=sum(r["success"] and r["steps"] == r["shortest"] for r in short))
        stats["other_tasks"] = dict(episodes=len(records)-len(short), qualified=others)
    return stats


def difficulty(records):
    failures=[r for r in records if not r["success"]]
    return dict(failures=len(failures),causes=dict(Counter(r["status"] for r in failures)),
        repeated_one=sum(len(r["commands"])>=8 and len(set(r["commands"][-8:]))==1 for r in failures),
        alternating=sum(len(r["commands"])>=8 and len(set(r["commands"][-2:]))==2 and
                        r["commands"][-8:]==r["commands"][-2:]*4 for r in failures),
        with_collision=sum(r["bumps"]>0 for r in failures),
        by_family=dict(Counter(r["family"] for r in failures)))


class OriginalEvaluation(CourseRide):
    """Only for replay of sealed E-0101 results before the feasible-length repair."""
    def __init__(self,row):
        super().__init__(enriched(row))
        self.shortest=self.row["shortest"]

    def record(self):
        result=super().record()
        if self.row.get("stage") in (4,5):
            result["qualified"]=bool(result["success"] and result["services"]==self.row["required"])
        return result


def evaluation_ride(folder):
    if not folder.resolve().is_relative_to(HERE):
        return lambda row: CourseRide(enriched(row))
    catalog=read(HERE/"legacy-evaluations.json")
    signature=catalog.get(folder.resolve().relative_to(HERE).as_posix())
    if signature is None:
        return lambda row: CourseRide(enriched(row))
    files=[folder/name for name in ("plan.json","rides.json","result.json")]
    if not all(f.is_file() for f in files) or archive_digest(*files)!=signature:
        raise ValueError(f"Changed archived evaluation: {folder}")
    return OriginalEvaluation


@torch.no_grad()
def evaluate(net,rows,folder,weights):
    plan=folder/"plan.json"
    tape,result=folder/"rides.json",folder/"result.json"
    require_plan(plan,tape,result)
    factory=evaluation_ride(folder)
    register(plan,dict(weights=digest(weights),ids=[r["name"] for r in rows],greedy=True))
    if result.exists() and not tape.is_file():
        raise ValueError("Missing evaluation rides")
    if tape.exists():
        records=read(tape)
        check_records(rows,records,factory)
        stats=dict(summarize(records),patterns=difficulty(records))
        if result.exists():
            return checked_summary(result,stats)
        save(result,stats)
        note(folder,"evaluation-end",dict(episodes=len(rows)))
        return stats
    note(folder,"evaluation-start",dict(count=len(rows)))
    rows=[enriched(r) for r in rows]
    net.eval()
    records=[]
    for i in range(0,len(rows),32):
        active=[CourseRide(r) for r in rows[i:i+32]]
        cache={}
        while active:
            views=[r.view() for r in active]
            new=list(dict.fromkeys(v for v in views if v not in cache))
            if new:
                actions=net(*trainer.tensors([trainer.encode(v) for v in new])).argmax(1).tolist()
                cache.update(zip(new,actions))
            keep=[]
            for ride,view in zip(active,views):
                if ride.step(cache[view])[1]:
                    records.append(ride.record())
                else:
                    keep.append(ride)
            active=keep
    assert len(records)==len(rows)==len({r["name"] for r in records})
    save(folder/"rides.json",records)
    stats=dict(summarize(records),patterns=difficulty(records))
    save(folder/"result.json",stats)
    note(folder,"evaluation-end",dict(episodes=len(rows)))
    return stats


class CourseDeck(RetryDeck):
    def __init__(self,current,prior,seed,variants):
        super().__init__(current,prior,seed,False)
        self.variants=variants
        self.short_queue=[]
        self.used_short=0

    def draw(self,local):
        if self.variants and self.i%10 in (0,3):
            if not self.short_queue:
                self.short_queue=self.rng.sample(self.variants,len(self.variants))
            self.i+=1
            self.used_short+=1
            return self.short_queue.pop()
        return super().draw(local)


def verified_result(name):
    """Recount a finished candidate on the registered dev maps without running a policy."""
    if Path(name).name!=name or name in ("",".",".."):
        raise ValueError("Invalid candidate folder")
    folder=HERE/name
    candidate=read(folder/"result.json")
    check_candidate(HERE,folder,candidate,lambda dest,weights: evaluate(None,assess_rows("dev"),dest,weights))
    return candidate


def transfer_parent(method,suffix=""):
    if method not in METHODS or suffix not in ("","-feasible"):
        raise ValueError("Unknown mixed curriculum")
    choices=[verified_result(f"{method}-mixed-{rate}{suffix}") for rate in ("normal","low")]
    if not all(r["eligible"] for r in choices):
        raise ValueError("Mixed curricula must have completed dev measurements")
    # The original order (normal, low) resolves an exact tie on both metrics.
    return min(choices,key=lambda r:(-r["score"],r["collisions"]))


def learner_for(method,rate):
    cfg=dict(method=method,lr=rate,batch=48,epsilon=[.15,.15])
    if method=="sarsa":
        learner=TraceLearner(cfg)
        trainer.restore(START/"state.pt.gz",learner)
        for g in learner.optim.param_groups:
            g["lr"]=rate
    else:
        from alternatives import make_learner
        donor_state(START/"state.pt.gz")
        learner=make_learner(cfg,START/"weights.pt")
    assert next(learner.net.parameters()).is_cuda
    return learner


def train(learner, current, prior, variants, weak, folder, seed, method):
    ids={r["name"] for r in current}
    assert len(ids)==len(current) and all("train" in r["name"] for r in current+prior+variants)
    plan=dict(method=method,lr=learner.optim.param_groups[0]["lr"],budget=BUDGET,seed=seed,
              route_length=digest(HERE/"route_length.py"),
              current=[r["name"] for r in current],review=[r["name"] for r in prior],
              short=[r["name"] for r in variants],initial_weak=weak,initial_updates=learner.updates)
    done=(folder/"train-result.json").exists()
    saved=(folder/"state.pt.gz").exists()
    if (done or saved) and not all((folder/name).is_file() for name in ("plan.json","short-maps.json")):
        raise ValueError("Missing original course registration")
    register(folder/"plan.json",plan)
    register(folder/"short-maps.json",variants)
    initial=initial_weights(learner.net.state_dict())
    deck=CourseDeck(current,prior,seed,variants)
    deck.weak.update({k:v for k,v in weak.items() if k in ids})
    seen=set()
    used=offset=0
    track=folder/"train.jsonl"
    if saved or done:
        state=resume_block(folder,learner,current,prior,BUDGET,variants=variants)
        deck,seen,used,offset=(state[k] for k in ("deck","covered","local","records_size"))
        if done:
            return deck.weak
    restore_tape(track,offset)
    note(folder,"train-start",dict(method=method))
    torch.cuda.reset_peak_memory_stats()
    learner.net.train()
    with patch.object(trainer,"OpenRide",CourseRide):
        while used<BUDGET or not ids<=seen:
            wanted=min(1024,BUDGET-used) if used<BUDGET else 1024
            if method=="grpo":
                from alternatives import group_wave
                rides=group_wave(learner,deck,wanted,CourseRide)
            else:
                rides=trainer.wave_train(learner,deck,wanted,previous.NAME)
            seen.update(r["name"] for r in rides)
            used+=sum(r["steps"] for r in rides)
            deck.observe(rides,f"{folder.name}/{used}")
            with track.open("a",encoding="utf-8") as f:
                for r in rides:
                    f.write(json.dumps(r,separators=(",",":"))+"\n")
            trainer.snapshot(folder/"state.pt.gz",learner,deck,seen,used,track.stat().st_size,initial=initial)
    trainer.freeze(learner.net,folder/"weights.pt")
    data=lines(track)
    stats=training_summary(data)
    assert stats["commands"]==used and ids<=seen
    stats.update(updates=learner.updates-plan["initial_updates"],sha256=digest(folder/"weights.pt"),
                 retry=len(deck.retries),unique_seen=sorted(seen),patterns=difficulty(data),
                 state_sha256=digest(folder/"state.pt.gz"),tape_sha256=digest(track),
                 short_draws=deck.used_short,peak_bytes=torch.cuda.max_memory_allocated(),loss=learner.last_loss)
    save(folder/"retry.json",deck.retries)
    save(folder/"train-result.json",stats)
    note(folder,"train-end",dict(commands=used,finishes=stats["successes"],updates=stats["updates"]))
    return deck.weak


def run(method,schedule,rate_name,variant=""):
    folder=HERE/(f"{method}-{schedule}-{rate_name}"+("-"+variant if variant else ""))
    if (folder/"result.json").exists():
        return verified_result(folder.name)
    rate=RATES[rate_name]
    learner=learner_for(method,rate)
    corpus=bank("train")
    stageval=bank("stage")
    open_check=lines(previous.E96/"stage.jsonl")
    open_train=read(E100/"training-bank.json")
    current_by={i:[r for r in corpus if r["stage"]==i] for i in range(1,7)}
    old=[r for t in (1,2,3) for r in [x for x in open_train if x["tier"]==t][:16]]
    source=digest(Path(__file__))
    feasible = method != "sarsa" or variant == "feasible"
    if folder.name=="sarsa-mixed-normal" and (folder/"config.json").exists():
        archived=digest(HERE/"course_registered_v1.py")
        if read(folder/"config.json")["source"]==archived:
            register(folder/"recovery.json",dict(before=archived,after=source,
                     last_completed=3,reason="IndexError before block 4; plateau each exhausted prefix at its registered maximum"))
            source=archived
    register(folder/"config.json",dict(method=method,schedule=schedule,lr=rate,device=torch.cuda.get_device_name(),
        initial=digest(START/"weights.pt"),source=source,train=digest(HERE.parent/"E-0095/data/train.jsonl"),
        stage=digest(HERE.parent/"E-0095/data/stage.jsonl"),torch=torch.__version__,cuda=torch.version.cuda,
        algorithm=digest(Path(__file__).with_name("alternatives.py")) if method!="sarsa" else digest(E100/"open_stage.py"),
        reward=previous.NAME,route_length=digest(HERE/"route_length.py"),
        short_start_resources="raise-to-distance" if feasible else "inherit",validation_after_each_block=True))
    stages=range(2,7) if schedule=="course" else [0]
    block=0
    weak={}
    for stage in stages:
        sizes=SIZES[stage-1] if stage else range(4)
        targets=[r for r in stageval if not stage or r["stage"]==stage]
        # A previous stage can have many more maps: balance review across skills.
        prior=old if stage else []
        if stage>2:
            prior=old+[r for s in range(2,stage) for r in current_by[s][:min(48,len(current_by[s]))]]
        before=START/"weights.pt" if block==0 else f/"weights.pt"
        baseline=evaluate(learner.net,targets,folder/f"s{stage}-before",before)
        deficient=[g for g,v in Counter(r["group"] for r in read(folder/f"s{stage}-before/rides.json")
                                         if not r["qualified"]).most_common()]
        for index,size in enumerate(sizes):
            current=current_by[stage][:size] if stage else [
                r for s,limits in enumerate(SIZES,1) for r in current_by[s][:limits[min(index,len(limits)-1)]]]
            for repeat in range(2):
                block+=1
                f=folder/f"b{block:03}-s{stage}-n{len(current)}-r{repeat}"
                seed=BASE_SEED+block
                variants=[]
                if repeat or (not stage and index):
                    parents=[r for r in current if r["group"] in deficient] or current
                    if not stage:
                        parents=current
                    radius=(3,6,10,16)[index]
                    variants=[v for row in parents if (v:=short_map(row,seed,radius,feasible=feasible))]
                weak=train(learner,current,prior,variants,weak,f,seed,method)
                stats=evaluate(learner.net,targets,f/"stage",f/"weights.pt")
                rides=read(f/"stage/rides.json")
                deficient=[g for g,v in Counter(r["group"] for r in rides if not r["qualified"]).most_common()]
                ok=bool(stage and passed(stage,rides))
                retained=None
                if ok:
                    retained=evaluate(learner.net,open_check,f/"open",f/"weights.pt")["qualified"]==48
                    for former in range(2,stage):
                        earlier=[row for row in stageval if row["stage"]==former]
                        dest=f/f"retain-{former}"
                        evaluate(learner.net,earlier,dest,f/"weights.pt")
                        retained=passed(former,read(dest/"rides.json")) and retained
                    ok=bool(retained)
                brief=dict(block=block,stage=stage,n=len(current),repeat=repeat,finishes=stats["successes"],
                           qualified=stats["qualified"],retained=retained,passed=ok,patterns=stats["patterns"])
                save(f/"verdict.json",brief)
                print(folder.name,json.dumps(brief),flush=True)
                if ok or (not stage and index<len(sizes)-1):
                    break
            if ok:
                break
        if stage and not ok:
            diagnosis=evaluate(learner.net,current,f/"train-diagnosis",f/"weights.pt")
            result=dict(eligible=False,failed_stage=stage,covered=len(current),blocks=block,
                        directory=f.name,training_diagnosis=diagnosis,stage=brief)
            save(folder/"result.json",result)
            return result
    weights=f/"weights.pt"
    dev=evaluate(learner.net,assess_rows("dev"),folder/"dev",weights)
    result=dict(eligible=True,score=dev["successes"],collisions=dev["bump_rate"],blocks=block,
                weights=str(weights.relative_to(HERE).as_posix()),sha256=digest(weights))
    save(folder/"result.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("method",choices=METHODS)
    p.add_argument("schedule",choices=("course","mixed"))
    p.add_argument("rate",choices=RATES)
    p.add_argument("--variant",choices=("feasible",),default="")
    args=p.parse_args()
    run(args.method,args.schedule,args.rate,args.variant)
