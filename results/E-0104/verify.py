"""Проверка E-0104 по первичным данным. Команды для повторной сверки берём из лент."""
from collections import Counter
from pathlib import Path
import math
import sys
import time

from paired import (ARMS, BANDS, DIPLOM, HERE, OLD, REG, QUOTAS, CourseDeck,
                    CourseRide, checked_weights, collect_bank, course, curriculum, digest,
                    initial_weights, lines, load_state, metrics, pools_for, read, register, torch)
from audit_maps import task_id
from block_restore import check_tape, replay_record, check_records, checked_summary


def load_evaluation(folder, tasks, weights):
    plan = read(folder/"plan.json")
    assert plan == dict(weights=digest(weights), ids=[r["name"] for r in tasks], greedy=True)
    records = read(folder/"rides.json")
    check_records(tasks, records, lambda r: CourseRide(course.enriched(r)))
    result = dict(course.summarize(records), patterns=course.difficulty(records))
    checked_summary(folder/"result.json", result)
    return {r["name"]:r for r in records}


def evaluate_stage(folder, tasks, weights):
    tape = load_evaluation(folder, tasks, weights)
    parts = []
    for i in range(1, 7):
        group = [tape[r["name"]] for r in tasks if r["stage"] == i]
        parts.append([sum(x["success"] for x in group), sum(x["qualified"] for x in group), len(group)])
    return dict(finishes=sum(x[0] for x in parts), qualified=sum(x[1] for x in parts),
                parts=parts, tape=digest(folder/"rides.json"))


def replay_deck(rows, pools, plan, name, weak):
    """Check all 8-map packs and retry draws, including the last partial optimizer wave."""
    deck = CourseDeck(pools[0], pools[1], plan["seed"], pools[2])
    deck.weak.update({k:v for k,v in weak.items() if k in deck.by_name})
    assert plan["weak"] == {k:list(v) for k,v in weak.items()}
    used, offset, updates = 0, 0, 0
    while offset < len(rows):
        target = min(1024, 8192-used) if used < 8192 else 1024
        start, new = offset, 0
        while new < target and offset < len(rows):
            names = [deck.draw(new)["name"] for _ in range(8)]
            pack = rows[offset:offset+32]
            group_base = plan["commands"]+used+new
            assert len(pack) == 32 and {r["grpo_group"] for r in pack} == set(range(group_base,group_base+8))
            assert all(names[r["grpo_group"]-group_base] == r["name"] for r in pack)
            new += sum(r["steps"] for r in pack)
            offset += 32
        used += new
        updates += 2 * math.ceil(new / 48)
        deck.observe(rows[start:offset], f"{name}/{used}")
    return deck, used, updates


def check_block(folder, pools, parent, weak, quota, seed, witnesses):
    stats = read(folder/"summary.json")
    plan = read(folder/"plan.json")
    assert digest(REG) == plan["registration"] and plan["seed"] == seed and plan["rides"] == quota
    assert (plan["parent"],plan["commands"],plan["updates"]) == parent
    assert plan["maps"] == digest(folder/"maps.json")
    assert read(folder/"maps.json") == dict(current=pools[0],review=pools[1],extra=pools[2])
    tasks = {r["name"]:r for pool in pools for r in pool}
    anchors = {name:witnesses[task_id(row)] for name,row in tasks.items()}
    assert all(r["split"] == "train" for r in anchors.values())
    state = load_state(folder/"state.pt.gz")
    assert stats["state_sha256"] == digest(folder/"state.pt.gz")
    assert stats["sha256"] == digest(folder/"weights.pt")
    checked_weights(folder/"weights.pt", state)
    tape = folder/"train.jsonl"
    assert digest(tape) == stats["tape_sha256"] and tape.stat().st_size == state["records_size"]
    episodes, wins = check_tape(tape, state, tasks, initial=parent[0])
    assert stats["successes"] == wins and stats["episodes"] == episodes == quota
    rows = lines(tape)
    for r in rows:
        rec = {k:v for k,v in r.items() if k not in ("grpo_member", "grpo_group")}
        assert r["shortest"] == anchors[r["name"]]["shortest"]
        assert replay_record(CourseRide(tasks[r["name"]]), r["commands"]) == rec
    deck, commands, updates = replay_deck(rows, pools, plan, folder.name, weak)
    assert commands == stats["commands"] and updates == stats["updates"]
    assert state["commands"] == parent[1]+commands and state["updates"] == parent[2]+updates
    assert stats["retry"] == len(deck.retries) and stats["extra"] == deck.used_short
    assert read(folder/"retry.json") == [list(v) for v in deck.retries]
    actual = state["deck"]
    assert deck.rng.getstate() == actual.rng.getstate()
    assert vars(deck).keys() == vars(actual).keys()
    assert all(vars(deck)[k] == vars(actual)[k] for k in vars(deck) if k != "rng")
    assert all(int(x["step"]) == state["updates"] for x in state["optimizer"]["state"].values())
    assert metrics(rows) == stats["groups"]
    for k,v in course.training_summary(rows).items():
        assert stats[k] == v
    assert stats["missing"] == sorted(set(deck.by_name)-state["covered"])
    assert stats["mean_return"] == sum(r["actual_return"] for r in rows) / quota
    sha = initial_weights(state["weights"])
    assert sha != parent[0]
    return (sha, state["commands"], state["updates"]), dict(deck.weak), rows, stats


def select_distances(pools, tape, levels, block):
    """Recount the policy's own decisions without using its saved selection."""
    total = Counter(r["name"] for r in tape)
    wins = Counter(r["name"] for r in tape if r["success"])
    choices = []
    for cur, orig in zip(pools[0], pools[1], strict=True):
        task, name = cur["name"], orig["name"]
        before = levels.get(name, 8)
        n = total[task]
        p = wins[task]/n if n else .5
        after = BANDS[max(0, min(5, BANDS.index(before)+int(p>=.75)-int(p<=.25)))]
        levels[name] = after
        choices.append(dict(name=name,task=task,draws=n,wins=wins[task],before=before,after=after))
    up = sum(c["after"]>c["before"] for c in choices)
    size = 200 if len(choices)==200 or up>=50 or block>=8 else 100
    return dict(advance=up,retreat=sum(c["after"]<c["before"] for c in choices),
                next_size=size,decisions=choices)


def compact(stats, stage, tape, pools):
    fields = ("episodes","commands","successes","retry","updates","groups","mean_return",
              "reached_cap","collisions","missing","sha256","tape_sha256","state_sha256")
    result = {k:stats[k] for k in fields if k in stats}
    result.update(stage=stage, n=len(pools[0]))
    names = {r["name"] for r in pools[0]}
    mains = [r for r in tape if r["name"] in names]
    result.update(current_name_rides=len(mains),current_name_finishes=sum(r["success"] for r in mains),
                  current_name_mean_shortest=sum(r["shortest"] for r in mains)/len(mains))
    return result


def wait_for(folder, watch):
    while not (folder/"result.json").is_file():
        if not watch:
            raise ValueError(f"Not complete: {folder}")
        time.sleep(20)


def verify(watch):
    cfg = read(REG)
    for key, sha in cfg["sources"].items():
        assert digest(DIPLOM/key) == sha
    banks = read(HERE/"banks.json")
    assert banks["registration"] == digest(REG) and banks["code"] == digest(HERE/"audit_maps.py")
    assert banks["witness_sha256"] == digest(HERE/"witnesses.json")
    witnesses = read(HERE/"witnesses.json")
    blocks, archived = curriculum()
    assert cfg["plans"] == archived
    bank, stage = collect_bank(), course.bank("stage")
    frozen = torch.load(HERE/"initial.pt",map_location="cpu",weights_only=True)["state"]
    assert cfg["initial_tensors"] == initial_weights(frozen)
    parent = (cfg["initial_tensors"],0,0)
    before = evaluate_stage(HERE/"before", stage, HERE/"initial.pt")
    store = dict(before=before, registration=digest(REG), blocks={})
    weak, levels, size, states, queues = {}, {}, 100, {}, {}
    for i, (_, seed, fixed) in enumerate(blocks, 1):
        for arm in (("common",) if i<=6 else ARMS):
            folder = HERE / arm / f"b{i:02}"
            wait_for(folder/"stage", watch)
            if i>=7:
                parent, weak = states[arm], queues[arm]
                source = HERE / ("common" if i==7 else arm) / f"b{i-1:02}"
                fork = read(folder/"fork.json")
                assert fork == dict(parent=source.relative_to(HERE).as_posix(),snapshot=digest(source/"state.pt.gz"),
                                    tensors=parent[0])
            pools = pools_for(bank,size,levels,i) if arm == "adaptive" else fixed
            parent, weak, rows, stats = check_block(folder,pools,parent,{} if i==6 else weak,QUOTAS[i-1],
                                                   seed,witnesses)
            if i==6:
                states = dict.fromkeys(ARMS, parent)
                queues = dict.fromkeys(ARMS, weak)
            elif i>6:
                states[arm], queues[arm] = parent, weak
            result = compact(stats, evaluate_stage(folder/"stage",stage,folder/"weights.pt"),rows,pools)
            if 6<=i<=11:
                ref = read(OLD/"grpo-adaptive-distance"/f"b{i-5:03}"/"map-decisions.json")
                if arm != "frozen":
                    choice = select_distances(pools,rows,levels,i)
                    assert choice == read(folder/"map-decisions.json")
                    size = choice["next_size"]
                    result.update(advance=choice["advance"],retreat=choice["retreat"],next_size=size)
                    taken = choice["decisions"]
                else:
                    taken = ref
                result.update(radius_before=dict(Counter(str(c["before"]) for c in taken)),
                              historical_up=sum(c["after"]>c["before"] for c in ref))
            key = folder.relative_to(HERE).as_posix()
            store["blocks"][key] = result
            print("verified",key,stats["episodes"],"stage",result["stage"]["finishes"],flush=True)
            register(folder/"checked.json",result)
    assert read(HERE/"frozen/b07/fork.json") == read(HERE/"adaptive/b07/fork.json")
    for arm in ARMS:
        wait_for(HERE / arm / "dev", watch)
        root = HERE/arm
        weights = root/"b12/weights.pt"
        assert read(HERE/"nomination.json")[arm] == digest(weights)
        load_evaluation(root/"dev",course.assess_rows("dev"),weights)
    store["dev"] = {arm:digest(HERE/arm/"dev/rides.json") for arm in ARMS}
    store["check_code"] = digest(Path(__file__))
    register(HERE/"verification.json",store)


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Assertions required")
    verify("--watch" in sys.argv)
