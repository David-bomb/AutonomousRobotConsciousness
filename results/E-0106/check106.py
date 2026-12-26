"""Independent check of published generations, exact old cutoffs and draw order."""
from collections import Counter
import argparse
import json
from pathlib import Path
import random
import zipfile

from generations import Store, bind, read, require, sha, decode
from runtime106 import ROOT, BRANCH, F, SEED, ARCH, MAN, plan, digest, pinned, load_original, fingerprint, freeze_queue
from train106 import TRAIN, BUDGETS, GROUPS, finished


def archive_rows(tag):
    name=BRANCH+("-r2" if tag=="r2" else "")
    ref=MAN["runs"][name]["used"]
    raw=pinned(F/"runs"/name/"groups.jsonl").read_bytes()
    text=b"".join(raw.splitlines(keepends=True)[:ref["all_groups"]])
    require(sha(text)==ref["tape_prefix"],"Old tape")
    entries=[json.loads(line) for line in text.splitlines()]
    require(entries[-1]["commands"]==ref["all_commands"],"Unconfirmed old limit")
    return entries


def inspect_branch(label, stop=None):
    reg=read(TRAIN)
    for k,h in reg["local_code"].items():
        require(digest(ROOT/k)==h,k)
    registration=digest(TRAIN)
    path=ROOT/label
    require(read(path/"run.json")==dict(branch=label,registration=registration,experiment="E-0106"),"label")
    log=Store(path/"generations",label,registration,BUDGETS)
    head=log.recover(stop)
    require(head is not None and (stop or finished(head)),"Not yet finished")
    return log


def load_net(frame):
    import torch
    data=decode((frame.folder/"state.pt").read_bytes(),frame.receipt)
    require(not any(not torch.isfinite(v).all() for v in data["net"].values()),"Nonfinite net")
    avg=data["adam"]["state"]
    require(len(avg)==10 and all(int(v["step"])==frame.end["updates"] and
            torch.isfinite(v["exp_avg"]).all() and torch.isfinite(v["exp_avg_sq"]).all() for v in avg.values()),
            "Inconsistent Adam")
    return data["net"]


def contents(log):
    for frame in log.frames:
        segment=(frame.folder/"groups.jsonl").read_bytes()
        require(sha(segment)==frame.receipt["segment"],"post-read change")
        yield from map(json.loads,segment.splitlines())


def differences(left,right):
    fields=("kind","task","mean_loss","rides","commands","updates")
    first={}
    tasks=Counter()
    for x,y in zip(left,right):
        require(x["group"]==y["group"],"Ordinals")
        for field in fields:
            if x[field]!=y[field] and field not in first:
                first[field]=x["group"]
        tasks["same_task" if x["task"]==y["task"] else "different_task"]+=1
        if x["kind"]=="retry" or y["kind"]=="retry":
            tasks["retry_either"]+=1
            tasks["retry_different"]+=int(x["task"]!=y["task"])
        if x["rides"]!=y["rides"] and "move" not in first:
            for j,(a,b) in enumerate(zip(x["rides"],y["rides"])):
                if a["commands"]!=b["commands"]:
                    offset=next((i for i,(l,r) in enumerate(zip(a["commands"],b["commands"])) if l!=r),
                                min(len(a["commands"]),len(b["commands"])))
                    first["move"]=dict(group=x["group"],member=j+1,step=offset+1,
                         same_task=x["task"]==y["task"],name=a["name"],
                         left=a["commands"][offset:offset+1],right=b["commands"][offset:offset+1],
                         left_return=a["actual_return"],right_return=b["actual_return"])
                    break
    return dict(left_groups=len(left),right_groups=len(right),first=first,aligned=tasks)


def check_rollouts(engine,log,physical):
    s=engine.schedule(engine.pools,SEED)
    groups=0
    commands=0
    updates=0
    stats=Counter()
    boundaries=[]
    trace=[]
    from block_restore import initial_weights
    for frame in log.frames:
        r=frame.receipt
        s.begin_block(plan(r["budget"]))
        raw=(frame.folder/"groups.jsonl").read_bytes()
        require(sha(raw)==r["segment"],"Changed segment")
        for line in raw.splitlines():
            row=json.loads(line)
            task,kind=s.next()
            require((task,kind)==(row["task"],row["kind"]),"Draw order")
            if row["wins"]!=4:
                s.weak.add(task)
            groups+=1
            size=0
            stats["retry"]+=int(kind=="retry")
            stats["varying"]+=int(row["varying"])
            stats["wins"]+=row["wins"]
            stats["rides"]+=len(row["rides"])
            require(row["accepted"] and row["group"]==groups,"Algorithm changed")
            for ride in row["rides"]:
                size+=ride["steps"]
                require(ride["name"]==engine.rows[task]["name"],"Wrong map")
                if physical:
                    replica=engine.course.CourseRide(engine.rows[task])
                    for j,move in enumerate(ride["commands"],1):
                        require(bool(replica.step(int(move))[1])==(j==ride["steps"]),"Terminal mismatch")
                    require(replica.record()==ride,"Historical physical mismatch")
            commands+=size
            updates+=2*((size+47)//48)
            require((row["commands"],row["updates"])==(commands,updates),"GRPO accounting")
        require(r["parts"]["queue"]==fingerprint(freeze_queue(s)),"Queue or RNG replay")
        report=dict(end=r["end"],budget=r["budget"],prefix=r["prefix"],parts=r["parts"],segment=r["segment"],closed=r["closed"])
        trace.append(report)
        if r["closed"] or groups in GROUPS:
            boundaries.append(dict(**report,tensors=initial_weights(load_net(frame)),totals=dict(stats)))
    return trace,boundaries


class SavedQueue:
    pass


def retained_states():
    """Never install an old optimizer. Compare passive data with frozen weights and prefix."""
    import torch
    from block_restore import initial_weights
    old=archive_rows("r2")
    result=[]
    path=F/"recovery-distance-20261211"/"retained"/(BRANCH+"-r2")
    tape=(F/"runs"/(BRANCH+"-r2")/"groups.jsonl").read_bytes().splitlines(keepends=True)
    for item in MAN["runs"][BRANCH+"-r2"]["closed"]:
        budget=item["threshold"]
        file=pinned(path/str(budget)/"state.pt")
        with zipfile.ZipFile(file) as z:
            require(z.testzip() is None,"Old CRC")
        with torch.serialization.safe_globals([(SavedQueue,"frontier.FamilySchedule"),random.Random,set]):
            state=torch.load(file,map_location="cpu",weights_only=True)
        weights=pinned(F/"runs"/(BRANCH+"-r2")/str(budget)/"weights.pt")
        frozen=torch.load(weights,map_location="cpu",weights_only=True)["state"]
        prefix=b"".join(tape[:item["groups"]])
        require(initial_weights(frozen)==initial_weights(state["net"]),"Historic state/net")
        require(all(item[k]==state[k] for k in ("groups","commands","updates")) and state["tape"]==len(prefix),
                "Historic state counters")
        require(old[item["groups"]-1]["commands"]==state["commands"],"Historic consumption")
        result.append(dict(budget=budget,state=digest(file),prefix=sha(prefix),tensors=initial_weights(frozen),
                    queue=fingerprint(freeze_queue(state["schedule"])),adam=fingerprint(state["adam"]),
                    rng=fingerprint([state["rng"],state["cpu"],state["cuda"]])))
    return result


def compare(engine):
    left=inspect_branch("A")
    right=inspect_branch("B")
    plan_cut=read(ROOT/"B/planned.json")
    restart=read(ROOT/"B/restarts"/(plan_cut["key"]+".json"))
    require(restart["parts"]==plan_cut["parts"] and restart["groups"]==16,"Planned restart")
    trace,boundaries=check_rollouts(engine,left,True)
    check,b2=check_rollouts(engine,right,False)
    require(trace==check and boundaries==b2,"Different state trajectories")
    first=list(contents(left))
    second=list(contents(right))
    require(first==second,"Different group records")
    for x,y in zip(left.frames,right.frames,strict=True):
        require((x.folder/"groups.jsonl").read_bytes()==(y.folder/"groups.jsonl").read_bytes(),"Byte mismatch")
    old={"first":archive_rows("first"),"r2":archive_rows("r2")}
    deltas={tag:differences(rows,first) for tag,rows in old.items()}
    deltas["old_pair"]=differences(old["first"],old["r2"])
    state=retained_states()
    end=trace[-1]["end"]
    result=dict(verified_by=digest(Path(__file__)),registration=digest(TRAIN),heads=[left.frames[-1].key,right.frames[-1].key],
        end=end,reached_both=end["groups"]>=4641 and end["commands"]>=721039,
        exact_groups=True,exact_all_recorded_states=True,physical_replay_of_shared_tape=True,
        generations=len(trace),B_restart=restart,comparison=deltas,boundaries=boundaries,
        preserved_r2=state,raw_legacy_state_verified_as_resumable=False)
    bind(ROOT/"state-trace.json",trace)
    result["trace"]=digest(ROOT/"state-trace.json")
    bind(ROOT/"verification.json",result)
    print("verified",end,len(trace),deltas,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--old-only",action="store_true")
    cli.add_argument("--check-prefix",type=int)
    args=cli.parse_args()
    engine=load_original()
    import torch
    torch.set_num_threads(1)
    if args.old_only:
        print("Old r2 points",len(retained_states()))
    elif args.check_prefix:
        log=inspect_branch("A",args.check_prefix)
        trace,summary=check_rollouts(engine,log,True)
        print(len(trace),summary[-1]["end"],summary[-1]["totals"])
    else:
        compare(engine)
