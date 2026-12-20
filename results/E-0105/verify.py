"""Verify independent CUDA repetitions against the reference A without updating either run."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from cuda_profile import HERE, ORIGINAL, PROJECT, fingerprint, guard
from train import schedule_hash

sys.addaudithook(guard)
sys.path.insert(0,str(ORIGINAL))
from paired_curriculum import course, curriculum
from block_restore import check_records, checked_summary, check_tape, checked_weights, initial_weights, load_state
from common import read, digest, lines
import torch


def same_file(roots, name):
    paths = [root/name for root in roots]
    if not all(p.is_file() for p in paths) or digest(paths[0]) != digest(paths[1]):
        raise ValueError(f"Different or absent {paths}")
    return paths[0]


def check_eval(roots, rows, weights):
    plan = read(same_file(roots,"plan.json"))
    assert plan == dict(weights=digest(weights),ids=[r["name"] for r in rows],greedy=True)
    tape = same_file(roots, "rides.json")
    records = read(tape)
    check_records(rows,records,lambda r:course.CourseRide(course.enriched(r)))
    result = dict(course.summarize(records),patterns=course.difficulty(records))
    checked_summary(same_file(roots,"result.json"),result)
    return dict(n=len(records),actions=result["commands"],finishes=result["successes"],
                qualified=result["qualified"],tape=digest(tape))


def verify_waves(folder, pools, start, plan, rows, waves):
    current, prior, extra = pools
    deck = course.CourseDeck(current,prior,plan["seed"],extra)
    deck.weak.update({k:tuple(v) for k,v in plan["initial_weak"].items() if k in deck.by_name})
    offset = used = 0
    updates = start["updates"]
    seen = set()
    body = sha256()
    with (folder/"train.jsonl").open("rb") as file:
        for i,rec in enumerate(waves):
            assert not (used >= course.BUDGET and set(deck.by_name)<=seen)
            wanted = min(1024, course.BUDGET-used) if used<course.BUDGET else 1024
            delta, begin = 0, offset
            while delta < wanted:
                pack = rows[offset:offset+32]
                assert len(pack) == 32
                batch = [deck.draw(delta)["name"] for _ in range(8)]
                base = start["commands"]+used+delta
                assert sorted((r["grpo_group"]-base,r["grpo_member"]) for r in pack) == [
                    (g,m) for g in range(8) for m in range(4)]
                for r in pack:
                    assert r["name"] == batch[r["grpo_group"]-base]
                    seen.add(r["name"])
                    body.update(file.readline())
                    delta += r["steps"]
                offset += len(pack)
            used += delta
            updates += 2*((delta+47)//48)
            deck.observe(rows[begin:offset],f"{folder.name}/{used}")
            assert rec["tape"] == body.hexdigest()
            assert rec["draws"] == schedule_hash(deck,seen)
            assert (rec["groups"],rec["commands"],rec["local"],rec["updates"]) == (
                offset//4,start["commands"]+used,used,updates)
    assert offset==len(rows) and set(deck.by_name)<=seen and used>=course.BUDGET
    return deck


def check_block(roots, pools, seed, parent, weak):
    files = ("initial.json","plan.json","short-maps.json","waves.jsonl","train.jsonl","retry.json","weights.pt")
    common = {name:same_file(roots,name) for name in files}
    start = read(common["initial.json"])
    assert start["registration"]==digest(HERE/"registration.json") and start["pools"]==fingerprint(pools)
    assert start["start"]==parent
    plan = read(common["plan.json"])
    assert plan["seed"]==seed and plan["initial_updates"]==parent["updates"] and plan["budget"]==course.BUDGET
    assert plan["initial_weak"]=={k:list(v) for k,v in weak.items()}
    assert read(common["short-maps.json"])==pools[2]
    assert [plan[k] for k in ("current","review","short")] == [[r["name"] for r in pool] for pool in pools]
    waves = lines(common["waves.jsonl"])
    tape = lines(common["train.jsonl"])
    deck = verify_waves(roots[0],pools,parent,plan,tape,waves)
    assert read(common["retry.json"])==[list(r) for r in deck.retries]
    summaries, signatures = [], []
    allowed = {r["name"] for pool in pools for r in pool}
    for root in roots:
        stats = read(root/"train-result.json")
        file = root/"state.pt.gz"
        assert digest(file)==stats["state_sha256"]
        assert digest(root/"weights.pt")==stats["sha256"]
        assert digest(root/"train.jsonl")==stats["tape_sha256"]==waves[-1]["tape"]
        state = load_state(file)
        episodes,wins = check_tape(root/"train.jsonl", state, allowed, initial=parent["weights"])
        assert state["records_size"]==(root/"train.jsonl").stat().st_size
        assert (episodes,wins) == (stats["episodes"],stats["successes"])
        checked_weights(root/"weights.pt",state)
        assert schedule_hash(state["deck"],state["covered"])==waves[-1]["draws"]
        assert [state["deck"].current,state["deck"].prior,state["deck"].variants]==pools
        end = dict(commands=state["commands"],updates=state["updates"],last_loss=state["loss"],
                   weights=initial_weights(state["weights"]), adam=fingerprint(state["optimizer"]),
                   shuffle=fingerprint(state["random"]),cpu=fingerprint(state["torch"]),gpu=fingerprint(state["gpu"]))
        assert end=={k:waves[-1][k] for k in end}
        assert stats["commands"]==state["local"] and stats["updates"]==end["updates"]-parent["updates"]
        assert stats["retry"]==len(deck.retries)
        assert all(int(x["step"])==end["updates"] for x in state["optimizer"]["state"].values())
        signatures.append(fingerprint({k:v for k,v in state.items() if k not in ("deck","binding")}))
        summaries.append({k:v for k,v in stats.items() if k not in ("state_sha256","peak_bytes")})
    assert signatures[0]==signatures[1] and summaries[0]==summaries[1]
    result = dict(waves=len(waves),episodes=episodes,commands=stats["commands"],updates=stats["updates"],
                  train_wins=wins,retries=stats["retry"],weights=stats["sha256"],tape=stats["tape_sha256"],
                  trace=digest(common["waves.jsonl"]),state=signatures[0],end=end)
    return result,deck.weak

def verify(label, through):
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    torch.set_num_threads(1)
    cfg = read(HERE/"registration.json")
    for name,value in cfg["sources"].items():
        assert digest(PROJECT/name)==value,name
    blocks, archived = curriculum()
    assert cfg["archives"]==archived
    runs = [HERE/"A", HERE/label]
    roots = [r/"scratch" for r in runs]
    for run in runs:
        assert read(run/"run.json")==dict(label=run.name,registration=digest(HERE/"registration.json"))
    first = same_file(roots,"initial.pt")
    weights = torch.load(first,weights_only=True,map_location="cpu")["state"]
    assert cfg["initial"]==initial_weights(weights)
    stage = course.bank("stage")
    result = dict(registration=digest(HERE/"registration.json"),check=digest(Path(__file__)),
                  reference="A",replica=label,initial=digest(first),blocks=[],
                  before=check_eval([r/"before" for r in roots],stage,first))
    parent = read(roots[0]/"b01/initial.json")["start"]
    assert parent["weights"]==cfg["initial"] and parent["commands"]==parent["updates"]==0
    if label=="B":
        cut,restart = [read(runs[1]/f) for f in ("cut.json","restart.json")]
        procs = [v for v in lines(runs[1]/"events.jsonl") if v["event"]=="process"]
        assert procs[0]["cut"] and procs[0]["pid"]!=restart["pid"] and procs[1]["pid"]==restart["pid"]
        assert cut["checkpoint"]==restart["checkpoint"]
        assert cut["wave"]==lines(roots[0]/"b01/waves.jsonl")[4]
        result["restart"] = dict(commands=cut["wave"]["commands"],updates=cut["wave"]["updates"],
                                 checkpoint=cut["checkpoint"],fresh_pid=procs[0]["pid"],resume_pid=restart["pid"])
    weak = {}
    for i,(_,seed,pools) in enumerate(blocks[:through],1):
        folders = [r/f"b{i:02}" for r in roots]
        row,weak = check_block(folders,pools,seed,parent,{} if i==6 else weak)
        targets = stage if i<=5 else [r for r in stage if r["stage"]==6]
        row["stage"] = check_eval([f/"stage" for f in folders],targets,folders[0]/"weights.pt")
        parent = row["end"]
        result["blocks"].append(row)
        print(i, row["waves"],row["episodes"],row["updates"],row["stage"]["finishes"],flush=True)
    if through==12:
        dev = check_eval([r/"dev" for r in roots],course.assess_rows("dev"),roots[0]/"b12/weights.pt")
        assert read(same_file(runs,"done.json"))==dict(weights=result["blocks"][-1]["weights"],
                                                       finishes=dev["finishes"],dev=dev["tape"])
        result["dev"] = dev
        result["totals"] = {key:sum(b[key] for b in result["blocks"])
                            for key in ("waves","episodes","commands","updates","train_wins","retries")}
        assert result["totals"]["updates"]==parent["updates"]
        assert result["totals"]["commands"]==parent["commands"]
        course.register(HERE/("verified.json" if label=="B" else label+"/verified.json"),result)
        print(result["totals"],dev)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--through",type=int,choices=range(1,13),default=12)
    verify("B",cli.parse_args().through)
