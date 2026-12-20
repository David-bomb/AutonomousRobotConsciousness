"""Общая проверка состояния и зачтённой части учебной ленты перед продолжением."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import torch
from common import SIZES, digest, evaluation_info, lines, read, registration


def restore_tape(track, offset):
    size=track.stat().st_size if track.exists() else 0
    if type(offset) is not int or not 0<=offset<=size:
        raise ValueError("Training tape is shorter than its checkpoint")
    if size>offset:
        with track.open("rb+") as stream:
            stream.seek(offset)
            with track.with_name(f"uncredited-{uuid4().hex}.jsonl").open("xb") as out:
                out.write(stream.read())
            stream.truncate(offset)


def load_state(path):
    with gzip.open(path,"rb") as src:
        return torch.load(src,weights_only=False,map_location="cpu")


def apply_state(learner,state):
    learner.net.load_state_dict(state["weights"])
    learner.optim.load_state_dict(state["optimizer"])
    if learner.target:
        learner.target.load_state_dict(state["target"])
    for k in ("replay","cursor","credit","commands","updates","baseline"):
        setattr(learner,k,state[k])
    learner.last_loss=state["loss"]
    learner.rng.setstate(state["random"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["gpu"])
    return state


def initial_weights(weights):
    """Use the same digest before training on CUDA and when reading a CPU state."""
    result=sha256()
    for name,value in sorted(weights.items()):
        result.update(json.dumps([name,str(value.dtype),list(value.shape)]).encode())
        result.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def block_name(folder):
    # Relative to results, including the experiment, arm and block. Allow a relocated copy.
    for parent in folder.parents:
        if len(parent.name)==6 and parent.name.startswith("E-") and parent.name[2:].isdigit():
            return folder.relative_to(parent.parent).as_posix()
    return folder.resolve().as_posix()


def plan_files(folder):
    plan=folder/("registered.json" if (folder/"registered.json").is_file() else "plan.json")
    if not plan.is_file():
        raise ValueError(f"Missing block registration in {folder}")
    return [plan]+[folder/name for name in ("initial.json","short-maps.json") if (folder/name).is_file()]


def checkpoint_binding(folder,initial,tape):
    return dict(block=block_name(folder),initial=initial,plan=archive_digest(*plan_files(folder)),tape=tape)


def check_binding(folder,state,initial,tape):
    if "binding" in state:
        if not initial or state["binding"]!=checkpoint_binding(folder,initial,tape):
            raise ValueError(f"Checkpoint branch, initial weights, plan or tape differ at {folder}")
        return
    # Historical states lack a branch identifier. Only the exact archived tuples are admissible.
    archive=Path(__file__).with_name("legacy-checkpoints.json")
    if digest(archive)!="7bc4309d19ee3b9543d35c614cc8b22c01e7b82c191870333a71dc362f0a171b":
        raise ValueError("Changed legacy checkpoint registry")
    known=read(archive)["blocks"].get(block_name(folder))
    if not known:
        raise ValueError(f"Unbound legacy checkpoint at {folder}")
    parts=[digest(folder/"state.pt.gz"),tape,*(digest(p) for p in plan_files(folder))]
    if known!=sha256(bytes.fromhex("".join(parts))).hexdigest():
        raise ValueError(f"Legacy checkpoint does not match its branch at {folder}")


def check_tape(track,state,allowed,*,initial=None):
    offset=state["records_size"]
    if type(offset) is not int or offset<=0 or not track.is_file() or track.stat().st_size<offset:
        raise ValueError("Missing or truncated training tape")
    seen=set()
    tape=sha256()
    steps=episodes=wins=0
    with track.open("rb") as stream:
        while stream.tell()<offset:
            line=stream.readline()
            if not line.endswith(b"\n") or stream.tell()>offset:
                raise ValueError("Incomplete ride at checkpoint boundary")
            tape.update(line)
            ride=json.loads(line)
            if (ride["name"] not in allowed or not ride["commands"] or ride["steps"]!=len(ride["commands"])
                    or set(ride["commands"]).difference("01234567")
                    or ride["status"] not in {"SUCCESS","EMPTY","LIMIT","BROKEN"}
                    or ride["success"] != (ride["status"]=="SUCCESS")):
                raise ValueError("Inconsistent ride in training tape")
            seen.add(ride["name"])
            steps+=ride["steps"]
            episodes+=1
            wins+=ride["success"]
    if steps!=state["local"] or seen!=set(state["covered"]):
        raise ValueError("Training tape differs from checkpoint counters")
    check_binding(track.parent,state,initial,tape.hexdigest())
    return episodes,wins


def checked_weights(path,state):
    frozen=torch.load(path,map_location="cpu",weights_only=True)["state"]
    if frozen.keys()!=state["weights"].keys() or any(
            not torch.equal(v,state["weights"][k]) for k,v in frozen.items()):
        raise ValueError("Checkpoint tensors differ from the frozen model")


def donor_state(path,*,expected_weights=None):
    """Validate a completed source block before transferring its network and optimizer."""
    folder=path.parent
    final=folder/"train-result.json"
    if not final.is_file() and folder.parent.name=="E-0100":
        final=folder/"result.json"
    track=folder/"train.jsonl"
    weights=folder/"weights.pt"
    if path.name!="state.pt.gz" or not all(p.is_file() for p in (path,final,track,weights)):
        raise ValueError(f"Incomplete donor block at {folder}")
    state=load_state(path)
    stats=read(final)
    declared=stats.get("sha256",stats.get("weights_sha256",stats.get("weights")))
    checkpoint=stats.get("state_sha256",stats.get("state"))
    if (state["records_size"]!=track.stat().st_size or digest(weights)!=declared
            or (expected_weights is not None and declared!=expected_weights)
            or (checkpoint is not None and digest(path)!=checkpoint)):
        raise ValueError(f"Changed donor artifacts at {folder}")
    # A transfer has its own starting model. Check the source against its registered block.
    check_binding(folder,state,state.get("binding",{}).get("initial"),digest(track))
    checked_weights(weights,state)
    return state


def resume_block(folder,learner,current,prior,budget,*,variants=None):
    """Do not touch the learner, truncate a tape or publish until the saved block agrees."""
    path=folder/"state.pt.gz"
    final=folder/"train-result.json"
    track=folder/"train.jsonl"
    state=load_state(path)
    deck=state["deck"]
    if (deck.current!=current or deck.prior!=prior or (variants is not None and deck.variants!=variants)
            or state["commands"]!=learner.commands+state["local"] or state["updates"]<learner.updates):
        raise ValueError("Checkpoint and requested training block differ")
    required={r["name"] for r in current}
    allowed=required | {r["name"] for r in prior} | {r["name"] for r in variants or ()}
    initial=initial_weights(learner.net.state_dict()) if "binding" in state else None
    episodes,wins=check_tape(track,state,allowed,initial=initial)
    if final.exists():
        stats=read(final)
        weights=folder/"weights.pt"
        expected=stats.get("sha256",stats.get("weights_sha256",stats.get("weights")))
        checkpoint=stats.get("state_sha256",stats.get("state"))
        if (state["local"]<budget or not required<=state["covered"] or track.stat().st_size!=state["records_size"]
                or stats["episodes"]!=episodes or stats["successes"]!=wins or stats["commands"]!=state["local"]
                or stats["updates"]!=state["updates"]-learner.updates or stats["updates"]<=0
                or stats.get("all_updates",state["updates"])!=state["updates"] or digest(weights)!=expected
                or (checkpoint is not None and digest(path)!=checkpoint)
                or ("tape_sha256" in stats and digest(track)!=stats["tape_sha256"])):
            raise ValueError("Completed block does not match the saved state, tape or weights")
        if variants is not None:
            # CourseDeck carries its own copy of the retry log inside the checkpoint.
            if (type(stats.get("retry")) is not int or stats["retry"]!=len(deck.retries)
                    or stats.get("short_draws")!=deck.used_short
                    or stats.get("unique_seen")!=sorted(state["covered"])
                    or read(folder/"retry.json")!=[list(row) for row in deck.retries]):
                raise ValueError("Course retry history differs from the saved state")
        checked_weights(weights,state)
    return apply_state(learner,state)


def archive_digest(*files):
    return sha256(b"".join(bytes.fromhex(digest(path)) for path in files)).hexdigest()


def require_plan(path, *artifacts):
    """An evaluation with existing evidence must already have its original plan."""
    if not path.is_file() and any(p.exists() for p in artifacts):
        raise ValueError(f"Missing original evaluation plan: {path}")


def replay_record(ride, commands):
    if not commands or not isinstance(commands,str) or set(commands).difference("01234567"):
        raise ValueError("Invalid commands on saved ride")
    for i,command in enumerate(commands,1):
        _,done=ride.step(int(command))
        if done != (i==len(commands)):
            raise ValueError(f"Wrong last command at {i}")
    return ride.record()


def check_records(rows, records, factory, *, partial=False):
    tasks={r["name"]:r for r in rows}
    seen=set()
    if not tasks or len(tasks)!=len(rows):
        raise ValueError("Empty or duplicate evaluation cohort")
    for record in records:
        name=record["name"]
        if name in seen or name not in tasks:
            raise ValueError(f"Unexpected or duplicate ride: {name}")
        if replay_record(factory(tasks[name]),record["commands"])!=record:
            raise ValueError(f"Ride differs from the registered task: {name}")
        seen.add(name)
    if not partial and seen!=tasks.keys():
        raise ValueError("Incomplete evaluation cohort")
    return seen


def checked_summary(path, expected):
    # JSON serializes integer keys such as direction indices as strings.
    stored=read(path)
    if stored!=json.loads(json.dumps(expected)):
        raise ValueError(f"Evaluation result differs from saved rides: {path}")
    return stored


def check_candidate(root, folder, candidate, recount):
    """Require the dev result used in ranking, including the tie-breaker."""
    dest=folder/"dev"
    if type(candidate.get("eligible")) is not bool or candidate["eligible"]!=(dest/"result.json").is_file():
        raise ValueError(f"Eligibility and saved dev evaluation differ: {folder}")
    if not candidate["eligible"]:
        if dest.exists() or "score" in candidate or "weights" in candidate:
            raise ValueError(f"Unresolved dev evaluation for an excluded candidate: {folder}")
        return
    weights=root/candidate["weights"]
    if (not weights.resolve().is_relative_to(folder.resolve()) or not weights.is_file()
            or digest(weights)!=candidate["sha256"]):
        raise ValueError(f"Candidate weights changed: {folder}")
    stats=recount(dest,weights)
    if (stats["episodes"]!=100 or type(candidate["score"]) is not int
            or (candidate["score"],candidate["collisions"])!=(stats["successes"],stats["bump_rate"])):
        raise ValueError(f"Candidate score or collision rate differs from dev rides: {folder}")


def saved_assessment(root, dest, rid, purpose, weights, rows):
    """Read a completed E-0095 assessment without registering or running a policy."""
    from runtime import Ride, summarize
    expected=registration(root,rid,purpose,evaluation_info(rows,weights))
    if read(dest/"registered.json")!=expected:
        raise ValueError(f"Changed assessment registration: {dest}")
    stream=dest/"rides.jsonl"
    records=lines(stream)
    check_records(rows,records,Ride)
    stats=summarize(records)
    stats.update(hash_weights=expected["weights"],hash_rides=digest(stream))
    return checked_summary(dest/"result.json",stats)


def verified_candidate(root, cfg, candidate, dev):
    """The driver and the report must rank the same run, weights and dev traces."""
    rid=cfg["id"]
    folder=root/"runs"/rid
    if candidate["id"]!=rid:
        raise ValueError(f"Cached result belongs to a different configuration: {rid}")
    check_candidate(root,folder,candidate,lambda dest,weights:
                    saved_assessment(root,dest,rid+"-DEV","Отбор на dev-100",weights,dev))
    if candidate["eligible"]:
        block=(root/candidate["weights"]).parent
        last=["s0-n900"] if cfg["schedule"]=="mixed" else [f"s6-n{n}" for n in SIZES[-1]]
        if block.parent!=folder or block.name not in last or (root/candidate["weights"])!=block/"weights.pt":
            raise ValueError(f"Not the final training block of {rid}")
    else:
        stage=candidate["failed_stage"]
        if (cfg["schedule"]!="adaptive" or type(stage) is not int or not 1<=stage<=len(SIZES)
                or candidate["max_size"]!=SIZES[stage-1][-1]):
            raise ValueError(f"Impossible stopping stage: {rid}")
        block=folder/f"s{stage}-n{candidate['max_size']}"
        if (candidate["folder"]!=block.relative_to(root).as_posix()
                or candidate["bank_checks"]!=digest(root/"data/manifest.json")
                or candidate["validation"]!=read(block/"stage/result.json")
                or candidate["train_greedy"]!=read(block/"diagnosis/result.json")
                or candidate["training"]!=read(block/"train-result.json")
                or candidate["misses"]!=[r["name"] for r in lines(block/"stage/rides.jsonl") if not r["qualified"]]):
            raise ValueError(f"Stopping evidence differs from the registered block: {rid}")
    plan=read(block/"registered.json")
    if (plan["id"]!=rid+"-"+block.name.upper() or plan["config"]!=cfg
            or plan["matrix"]!=digest(root/"matrix.json") or plan["bank"]!=digest(root/"data/manifest.json")
            or read(block/"train-result.json")["weights"]!=digest(block/"weights.pt")):
        raise ValueError(f"Invalid training block for candidate {rid}")
    return candidate
