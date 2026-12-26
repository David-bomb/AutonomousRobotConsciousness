"""Проверить, можно ли обучать обратному направлению на реальном собственном маршруте."""
from collections import Counter, defaultdict
from pathlib import Path

import torch

from frontier_data import FOLDER, shape
from leader_frontier import ACTOR, OUT as SOURCE
from maze.interface import Move
from policy_impl import Navigator
from protocol import HERE, course, digest, identity, read
from teacher_fork_probe import drive
from trace_loops import OUT as TRACES

OUT=HERE/"reverse-own-traces"
OPPOSITE=[next(i for i,b in enumerate(Move) if b.value==(-a.value[0],-a.value[1])) for a in Move]


def reversed_row(row):
    swapped=[s.translate(str.maketrans("AB","BA")) for s in row["grid"]]
    new=dict(row,name=row["name"]+"-reversed",grid=swapped,parent=row["name"])
    new["task_id"]=identity(new)
    assert new["task_id"]!=row["task_id"] and shape(swapped)==row["geometry"]
    new["feasible_length"]=course.CourseRide(new).shortest
    return new


def check(row,source,back,net):
    native=course.CourseRide(row)
    edges=[]
    for i,c in enumerate(source["commands"],1):
        pos=native.view().position
        assert native.step(int(c))[1]==(i==len(source["commands"]))
        nxt=native.view().position
        if nxt!=pos:
            edges.append((nxt,pos,OPPOSITE[int(c)]))
    assert native.record()==source
    env=course.CourseRide(back)
    rejection=None
    done=False
    for start,end,a in reversed(edges):
        assert env.view().position==start
        _,done=env.step(a)
        if env.view().position!=end:
            rejection="inverse transition differs"
            break
        if done:
            break
    record=env.record()
    feasible=back["feasible_length"] is not None
    if not done or not record["success"]:
        rejection=rejection or record["status"]
    if rejection is None:
        assert feasible and record["bumps"]==0 and env.view().position==course.locate(back["grid"],"B")
    greedy=drive(net,course.CourseRide(back),{})[1] if feasible else None
    return dict(forward_steps=source["steps"],forward_return=source["actual_return"],edges=len(edges),rejection=rejection,
                actual_reverse=record,greedy_reverse=greedy,reverse_feasible=feasible,reverse_id=back["task_id"])


def main():
    torch.set_num_threads(1)
    original={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    ids=read(TRACES/"registration.json")["ids"]
    assert len(set(ids))==573
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    course.register(OUT/"registration.json",dict(train=digest(FOLDER/"train.json"),traces=digest(TRACES/"result.json"),
        calibration=digest(SOURCE/"calibration-result.json"),weights=digest(ACTOR/"weights.pt"),code=digest(Path(__file__)),
        design="Swap native A and B on each of 573 released train geometries with an actual recorded success. Preserve walls, services and initial stocks. Read only observed position changes along the verified source route. Replay their inverse moves in reverse chronological order until natural termination; discard any route which fails. No computed solution. Compare the frozen 28 policy's greedy success forward and backward on the physically feasible reverse tasks.",
        rule="Consider additional direction training only if >=100 new reversed tasks are physically finished by replay of the actual movements, >=30 of those are missed by the greedy leader, and at least four train families are represented. Reverse routes are auxiliary train data and do not count as original-map or dev successes."))
    net=Navigator().eval()
    net.load_state_dict(torch.load(ACTOR/"weights.pt",map_location="cpu",weights_only=True)["state"])
    totals=Counter()
    families=defaultdict(Counter)
    examples={}
    for tid in ids:
        if (HERE/"verified-target.json").exists(): return
        row=original[tid]
        assert row["geometry"] not in excluded and "train" in row["name"]
        clean=read(TRACES/"cases"/(tid+".json"))
        raw=clean["verified"] or clean["raw"]
        reverse=reversed_row(row)
        path=OUT/"cases"/(tid+".json")
        if not path.exists():
            course.register(path,check(row,raw,reverse,net))
        d=read(path)
        assert d["reverse_id"]==reverse["task_id"] and d["forward_steps"]==raw["steps"]
        base=read(SOURCE/"calibration"/(tid+".json"))["greedy"]
        can=d["reverse_feasible"]
        replay=d["rejection"] is None
        greedy=bool(d["greedy_reverse"]["success"]) if can else False
        for c in (totals,families[row["family"]]):
            c.update(maps=1,reverse_feasible=int(can),reverse_replay=int(replay),reverse_greedy=int(greedy),
                     forward_greedy=int(base["success"]),forward_greedy_on_reversible=int(replay and base["success"]),
                     reverse_greedy_on_reversible=int(replay and greedy),reversible_greedy_missed=int(replay and not greedy),
                     rejected_infeasible=int(not can),failed_on_feasible=int(can and not replay),
                     replay_commands=d["actual_reverse"]["steps"],greedy_commands=d["greedy_reverse"]["steps"] if can else 0)
        if replay:
            examples[tid]=dict(id=reverse["task_id"],family=row["family"],tape=digest(path))
    gate=totals["reverse_replay"]>=100 and totals["reversible_greedy_missed"]>=30 and sum(v["reverse_replay"]>0 for v in families.values())>=4
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),totals=totals,families=families,eligible=gate,examples=examples))
    print("Physically reversed own routes",dict(totals),gate,flush=True)


if __name__=="__main__":
    main()
