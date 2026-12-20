"""После закрытия пары: сверка учебных лент и действий замороженных политик."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from math import isclose
from paired_curriculum import CFG, HERE, OLD, course, curriculum, expected_registration, source_hashes
from alternatives import PolicyLearner
from common import digest, read, save
from maze.environment import Environment
from maze.levels import Level


@lru_cache(maxsize=None)
def feasible_length(grid, fuel, health):
    level = Level.parse("\n".join(["audit", f"{fuel} {health}", *grid]))
    env = Environment(level)
    return course.shortest_finish(level, env.limit, env.health_period)


def check_return(ride, shortest):
    won = ride["status"] == "SUCCESS"
    if ride["shortest"] != shortest or ride["success"] != int(won):
        raise ValueError("Recorded length or outcome differs from the reference")
    if won and (shortest is None or ride["steps"] < shortest):
        raise ValueError("Successful tape is shorter than a feasible route")
    expected = 1 - course.previous.excess_penalty(ride["steps"], shortest) if won else 0
    if not isclose(expected, ride["actual_return"], rel_tol=0, abs_tol=1e-10):
        raise ValueError("Training return differs from the registered task")


def check_budget(rows, plan, stats, offset, initial_updates, *, deck=None, block=None):
    """Replay the eight starts per draw and the two epochs of group_wave."""
    budget=plan["budget"]
    if (budget!=course.BUDGET or plan["initial_updates"]!=initial_updates or not rows
            or len(rows)%32 or stats["commands"]<budget):
        raise ValueError("Incomplete GRPO training block or wrong starting point")
    used=wave=updates=informative=wave_start=0
    missing=set(plan["current"])
    for start in range(0,len(rows),32):
        if not wave and used>=budget and not missing:
            raise ValueError("Extra GRPO draws after the block had to stop")
        first=offset+used+wave
        groups={i:[] for i in range(first,first+8)}
        draws=[deck.draw(wave)["name"] for _ in groups] if deck is not None else None
        for r in rows[start:start+32]:
            if r["grpo_group"] not in groups:
                raise ValueError("Wrong GRPO group index")
            groups[r["grpo_group"]].append(r)
            missing.discard(r["name"])
            wave+=r["steps"]
        for slot,group in enumerate(groups.values()):
            if sorted(r["grpo_member"] for r in group)!=[0,1,2,3] or len({r["name"] for r in group})!=1:
                raise ValueError("Incomplete or mixed GRPO group")
            if draws is not None and draws[slot]!=group[0]["name"]:
                raise ValueError("Wrong draw from the GRPO training deck")
            informative+=len({r["actual_return"] for r in group})>1
        if wave >= (min(1024,budget-used) if used<budget else 1024):
            updates+=2*((wave+CFG["batch"]-1)//CFG["batch"])
            used+=wave
            if deck is not None:
                deck.observe(rows[wave_start:start+32],f"{block.name}/{used}")
                wave_start=start+32
            wave=0
    if missing or wave or used!=stats["commands"] or updates!=stats["updates"]:
        raise ValueError("GRPO command or update count differs from the tape")
    return informative


def check_sampling(block, rows, plan, stats, pools, weak, totals, legacy):
    """Reconstruct each draw and the exact retry queue without updating a learner."""
    if plan["initial_weak"]!={name:list(reason) for name,reason in weak.items()}:
        raise ValueError(f"Wrong initial retry queue at {block}")
    current,prior,short=pools
    deck=course.CourseDeck(current,prior,plan["seed"],short)
    deck.weak.update({name:reason for name,reason in weak.items() if name in deck.by_name})
    informative=check_budget(rows,plan,stats,totals["commands"],totals["updates"],deck=deck,block=block)
    retries=read(block/"retry.json")
    if (retries!=[list(item) for item in deck.retries] or type(stats.get("retry")) is not int
            or stats["retry"]!=len(retries)):
        raise ValueError(f"Inconsistent retry history at {block}")
    expected=course.summarize(rows) if legacy else course.training_summary(rows)
    expected.update(unique_seen=sorted({r["name"] for r in rows}),patterns=course.difficulty(rows),
                    short_draws=deck.used_short)
    if any(stats.get(k)!=v for k,v in expected.items()):
        raise ValueError(f"Wrong training totals at {block}")
    return informative,deck.weak,len(retries)


def last_weights(root, nominee, count):
    path=root/f"b{count:02}"/"weights.pt"
    expected=read(path.parent/"train-result.json")["sha256"]
    if (nominee!=dict(path=path.relative_to(root.parent).as_posix(),sha256=expected)
            or digest(path)!=expected):
        raise ValueError("Nomination must be the last checkpoint of this arm")
    return path


def archived_training(root):
    """Only the recorded pair predates the change in service qualification."""
    manifest=HERE/"short-navigation-audit.json"
    if digest(manifest)!=read(HERE/"source-revision-v4.json")["archived_train"]:
        raise ValueError("Changed archive of the paired training tapes")
    archived=read(manifest)["E-0102"]["branches"].get(root.name)
    if not archived:
        return False
    tapes=sha256()
    for path in sorted(root.glob("b*/train.jsonl")):
        tapes.update(path.parent.name.encode()+b"\0"+bytes.fromhex(digest(path)))
    return tapes.hexdigest()==archived["train_sha256"]


def training_ride(record, row, shortest, *, legacy=False):
    check_return(record, shortest)
    physical={k:v for k,v in record.items() if k not in ("grpo_member","grpo_group")}
    course.check_ride(physical,row,training=legacy,legacy_service=legacy)


def checked_assessment(folder,rows,weights,*,legacy=False):
    """Recount the entire stored cohort without consulting a policy or a closed split."""
    plan=read(folder/"plan.json")
    ids=[row["name"] for row in rows]
    tasks={row["name"]:row for row in rows}
    if (not ids or len(ids)!=len(tasks) or plan!=dict(weights=digest(weights),ids=ids,greedy=True)
            or plan["greedy"] is not True):
        raise ValueError(f"Wrong assessment plan at {folder}")
    records=read(folder/"rides.json")
    if len(records)!=len(ids) or {r["name"] for r in records}!=tasks.keys():
        raise ValueError(f"Incomplete assessment at {folder}")
    for r in records:
        course.check_ride(r,tasks[r["name"]],legacy_service=legacy)
    stats=dict(course.summarize(records),patterns=course.difficulty(records))
    if read(folder/"result.json")!=stats:
        raise ValueError(f"Assessment differs from saved rides at {folder}")
    return stats


def public_assessments(root,count,legacy):
    stage=course.bank("stage")
    dev=course.assess_rows("dev")
    final=[r for r in stage if r["stage"]==6]
    if len(stage)!=100 or len(dev)!=100 or len(final)!=10:
        raise ValueError("Incorrect dev or stage cohort")
    before=checked_assessment(root/"before",stage,root/"initial.pt",legacy=legacy)
    stages=[]
    for i in range(1,count+1):
        block=root/f"b{i:02}"
        stages.append(checked_assessment(block/"stage",stage if i<=5 else final,block/"weights.pt",legacy=legacy))
    after=checked_assessment(root/"dev",dev,root/f"b{count:02}"/"weights.pt",legacy=legacy)
    return before,stages,after


def training_log(root, historical, blocks):
    totals = Counter()
    progress = []
    if len(historical)!=12 or len(blocks)!=12:
        raise ValueError("The registered pair requires all twelve training blocks")
    legacy=archived_training(root)
    before,stages,after=public_assessments(root,len(blocks),legacy)
    weak={}
    for i, (original, (_, _, pools)) in enumerate(zip(historical, blocks, strict=True), 1):
        if i==6:  # compare.main starts the adaptive schedule with a fresh queue.
            weak={}
        block = root / f"b{i:02}"
        plan = read(block / "plan.json")
        expected = read(original / "plan.json")
        if plan["route_length"]!=digest(OLD/"route_length.py"):
            raise ValueError("Wrong route length implementation")
        for field in ("current", "review", "short", "budget", "seed", "method", "lr"):
            if plan[field]!=expected[field]:
                raise ValueError(f"Wrong {field} in block {i}")
        if read(block/"short-maps.json")!=read(original/"short-maps.json"):
            raise ValueError(f"Changed short training maps in block {i}")
        stats = read(block / "train-result.json")
        if digest(block/"weights.pt")!=stats["sha256"]:
            raise ValueError(f"Wrong weights in block {i}")
        if not legacy and stats.get("tape_sha256")!=digest(block/"train.jsonl"):
            raise ValueError("Changed GRPO training tape")
        rows = course.lines(block / "train.jsonl")
        visited = {r["name"] for r in rows}
        if not set(plan["current"])<=visited<=set(plan["current"]+plan["review"]+plan["short"]):
            raise ValueError(f"Wrong training coverage in block {i}")
        informative,weak,retry=check_sampling(block,rows,plan,stats,pools,weak,totals,legacy)
        maps = {row["name"]:row for pool in pools for row in pool}
        lengths = {name:feasible_length(tuple(row["grid"]), row["fuel"], row["health"])
                   for name,row in maps.items()}
        for r in rows:
            if "train" not in r["name"] or r["steps"]!=len(r["commands"]):
                raise ValueError(f"Invalid training tape in block {i}")
            training_ride(r,maps[r["name"]],lengths[r["name"]],legacy=legacy)
        totals.update({k:stats[k] for k in ("episodes", "commands", "successes", "updates")})
        totals.update(groups=len(rows)//4,informative=informative,retry=retry)
        stage = stages[i-1]
        progress.append(dict(block=i, maps=len(plan["current"]), stage_finishes=stage["successes"],
                             stage_maps=stage["episodes"], mean_train_return=sum(r["actual_return"] for r in rows)/len(rows)))
    return dict(training=dict(totals),blocks=progress,before=before["successes"],dev=after["successes"])


@course.torch.no_grad()
def verify():
    outcome = read(HERE / "result.json")
    registration = expected_registration()
    if source_hashes() != registration["sources"]:
        raise ValueError("Source files differ from the paired registration")
    nominees = read(HERE / "nomination.json")
    historical = [p for phase in ("grpo-mixed-low", "grpo-adaptive-distance")
                  for p in sorted((OLD / phase).glob("b[0-9][0-9][0-9]*"))]
    assert len(historical) == 12
    blocks, sources = curriculum()
    assert sources == registration["archived_blocks"]
    if set(nominees)!=set(registration["arms"]):
        raise ValueError("Unexpected nomination roster")
    checked={arm:(training_log(HERE/arm,historical,blocks),
                  last_weights(HERE/arm,nominees[arm],len(blocks))) for arm in registration["arms"]}
    layouts = {r["name"]:course.enriched(r) for r in course.assess_rows("official")}
    assert len(layouts) == 100
    summary = {}
    winners = {}
    for arm in registration["arms"]:
        root = HERE / arm
        audit,weights = checked[arm]
        assert digest(weights) == nominees[arm]["sha256"] == read(root / "validation/plan.json")["weights"]
        def state(path):
            return course.torch.load(path, weights_only=True, map_location="cuda")["state"]
        net = PolicyLearner(registration["cfg"]).net
        initial = state(root / "initial.pt")
        pretrained = state(course.START / "weights.pt")
        assert all(course.torch.equal(v, initial[k]) for k,v in net.state_dict().items()) == (arm == "scratch")
        assert all(course.torch.equal(v, initial[k]) for k,v in pretrained.items()) == (arm == "sarsa")
        net.load_state_dict(state(weights))
        net.eval()
        records = read(root / "validation/rides.json")
        assert len(records) == 100 and {r["name"] for r in records} == layouts.keys()
        commands = 0
        for i in range(0, 100, 16):
            active = [(course.CourseRide(layouts[r["name"]]), r) for r in records[i:i+16]]
            cache = {}
            while active:
                views = [ride.view() for ride, _ in active]
                fresh = list(dict.fromkeys(v for v in views if v not in cache))
                if fresh:
                    predicted = net(*course.trainer.tensors([course.trainer.encode(v) for v in fresh])).argmax(1).tolist()
                    cache.update(zip(fresh, predicted))
                keep = []
                for (ride, record), view in zip(active, views):
                    action = int(record["commands"][ride.env.steps])
                    assert cache[view] == action
                    commands += 1
                    if ride.step(action)[1]:
                        assert ride.record() == record
                    else:
                        keep.append((ride, record))
                active = keep
        winners[arm] = {r["name"] for r in records if r["success"]}
        assert len(winners[arm]) == outcome["finishes"][arm]
        family = Counter(r["family"] for r in records if r["success"])
        audit.update(validation=len(winners[arm]), matched_commands=commands, finishes_by_family=dict(family),
                     stops=dict(Counter(r["status"] for r in records)), initial=digest(root/"initial.pt"),
                     weights=digest(weights))
        summary[arm] = audit
    a, b = winners["scratch"], winners["sarsa"]
    assert (len(a & b), len(a-b), len(b-a), 100-len(a | b)) == tuple(
        outcome[k] for k in ("both", "scratch_only", "sarsa_only", "neither"))
    save(HERE / "verification.json", dict(arms=summary, paired=outcome))
    print(outcome)


if __name__ == "__main__":
    verify()
