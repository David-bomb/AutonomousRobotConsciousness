"""После закрытия пары: сверка учебных лент и действий замороженных политик."""
from collections import Counter, defaultdict
from functools import lru_cache
from math import isclose
from paired_curriculum import HERE, OLD, course, curriculum, expected_registration, source_hashes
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


def training_log(root, historical, blocks):
    totals = Counter()
    progress = []
    for i, (original, (_, _, pools)) in enumerate(zip(historical, blocks, strict=True), 1):
        block = root / f"b{i:02}"
        plan = read(block / "plan.json")
        expected = read(original / "plan.json")
        for field in ("current", "review", "short", "budget", "seed", "method", "lr"):
            assert plan[field] == expected[field]
        assert read(block / "short-maps.json") == read(original / "short-maps.json")
        stats = read(block / "train-result.json")
        assert digest(block / "weights.pt") == stats["sha256"]
        rows = course.lines(block / "train.jsonl")
        visited = {r["name"] for r in rows}
        assert set(plan["current"]) <= visited <= set(plan["current"] + plan["review"] + plan["short"])
        groups = defaultdict(list)
        lengths = {row["name"]:feasible_length(tuple(row["grid"]), row["fuel"], row["health"])
                   for pool in pools for row in pool}
        for r in rows:
            assert "train" in r["name"] and r["steps"] == len(r["commands"])
            check_return(r, lengths[r["name"]])
            groups[r["grpo_group"]].append(r)
        for group in groups.values():
            assert sorted(r["grpo_member"] for r in group) == [0, 1, 2, 3] and len({r["name"] for r in group}) == 1
        assert (len(rows), sum(r["steps"] for r in rows), sum(r["success"] for r in rows)) == (
            stats["episodes"], stats["commands"], stats["successes"])
        totals.update({k:stats[k] for k in ("episodes", "commands", "successes", "updates", "retry")})
        totals.update(groups=len(groups), informative=sum(len({r["actual_return"] for r in g}) > 1 for g in groups.values()))
        stage = read(block / "stage/result.json")
        progress.append(dict(block=i, maps=len(plan["current"]), stage_finishes=stage["successes"],
                             stage_maps=stage["episodes"], mean_train_return=sum(r["actual_return"] for r in rows)/len(rows)))
    return dict(training=dict(totals), blocks=progress, before=read(root / "before/result.json")["successes"],
                dev=read(root / "dev/result.json")["successes"])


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
    layouts = {r["name"]:course.enriched(r) for r in course.assess_rows("official")}
    assert len(layouts) == 100
    summary = {}
    winners = {}
    for arm in registration["arms"]:
        root = HERE / arm
        audit = training_log(root, historical, blocks)
        weights = HERE / nominees[arm]["path"]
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
