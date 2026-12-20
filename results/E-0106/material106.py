"""Re-select W28 and A26 teaching material from TRAIN tapes, without updating any network."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import ast
import json
import random
import zipfile

from generations import bind, pack, sha, read, require
from runtime106 import ROOT, BRANCH, F, BANK, MAN, load_original, digest, pinned
from check106 import inspect_branch, contents, archive_rows

R2=BRANCH+"-r2"
DIR=ROOT/"material"
NATIVE=F/"native-exposure"
ACHIEVED=F/"achieved-goals"
EXTRA="fe3f3726ff64a69e05328071642b5a224816486ae7b0758f9d57fc3810783983"


def archived_sources():
    inventory=read(pinned(NATIVE/"through-registered.json"))
    index=read(pinned(NATIVE/"snapshot-list.json"))
    require(len(index["cutoffs"])==84,"Branch count")
    for item in index["cutoffs"]:
        summary=pinned(F/item["summary"])
        branch=summary.parent.parent
        name=branch.name
        require(digest(summary)==item["sha"],"Snapshot changed")
        cutoff=read(summary)["groups"]
        path=pinned(branch/"groups.jsonl")
        with path.open("rb") as stream:
            prefix=b"".join(stream.readline() for _ in range(cutoff))
        require(sha(prefix)==inventory["branches"][name]["tape_prefix"],"Prefix mismatch")
        yield name, map(json.loads,prefix.splitlines())


def native_choices(native,source):
    best={}
    name,rows=source
    for i,group in enumerate(rows,1):
        require(group["group"]==i,"Ordinal")
        tid=group["task"]
        if tid not in native:
            continue
        for j,r in enumerate(group["rides"]):
            require(r["name"]==native[tid]["name"],"Wrong native row")
            if not r["success"]:
                continue
            before=best.get(tid)
            if before is None or (r["steps"],r["commands"])<(before["steps"],before["commands"]):
                best[tid]=dict(source_branch=name,source_group=i,source_ride=j,**r)
    return best


def merge(sources,replace):
    best={}
    for name,candidates in sources.items():
        for tid,row in replace.get(name,candidates).items():
            old=best.get(tid)
            if old is None or (row["steps"],row["commands"])<(old["steps"],old["commands"]):
                best[tid]=row
    return best


def changes(old,new):
    shared=old.keys()&new.keys()
    gained=sorted(new.keys()-old.keys())
    lost=sorted(old.keys()-new.keys())
    paths=sorted(k for k in shared if old[k]["commands"]!=new[k]["commands"])
    shorter=sum(len(new[k]["commands"])<len(old[k]["commands"]) for k in paths)
    longer=sum(len(new[k]["commands"])>len(old[k]["commands"]) for k in paths)
    targets=sorted(k for k in shared if old[k]["actual_return"]!=new[k]["actual_return"])
    return dict(n_before=len(old),n_after=len(new),remaining=len(shared),added=len(gained),missing=len(lost),
        changed_moves=len(paths),identical_moves=len(shared)-len(paths),shorter=shorter,longer=longer,
        different_returns=len(targets),same_moves_different_return=len(set(targets)-set(paths)),
        steps_before=sum(len(v["commands"]) for v in old.values()),steps_after=sum(len(v["commands"]) for v in new.values()),
        ids=dict(gained=gained,lost=lost,commands=paths,returns=targets))


def check_w28(native):
    candidates={name:native_choices(native,(name,tape)) for name,tape in archived_sources()}
    old=merge(candidates,{})
    require(old==read(pinned(NATIVE/"success-inventory.json"))["best"],"Invalid historical W28 reconstruction")
    return candidates,old


def relocate_functions():
    from frontier_data import register_row, shape
    from protocol import course
    source=pinned(F/"endpoint_data.py")
    tree=ast.parse(source.read_text("utf8"))
    definitions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ("physical","relocate")]
    scope=dict(course=course,shape=shape,register_row=register_row)
    exec(compile(ast.Module(definitions,[]),str(source),"exec"),scope)
    return scope["relocate"],scope["physical"]


def achieved(native,tape,course):
    from maze.grid import wave
    relocate,physical=relocate_functions()
    reg=read(pinned(ACHIEVED/"inventory-registration.json"))
    require(reg["script"]==digest(pinned(F/"achieved_inventory.py")),"Wrong rules")
    first={}
    for group in tape:
        if group["task"] in native:
            first.setdefault(group["task"],group)
    goals=defaultdict(list)
    sources={}
    best={}
    positives=0
    by_family=Counter()
    for tid,group in first.items():
        row=native[tid]
        grid=tuple(row["grid"])
        start=course.locate(grid,"A")
        end=course.locate(grid,"B")
        forward={p:d for p,d,_ in wave(grid,[start])}
        reverse={p:d for p,d,_ in wave(grid,[end])}
        visited={}
        hits=[]
        for j,record in enumerate(group["rides"]):
            walk=course.CourseRide(row)
            locations={}
            for step,action in enumerate(record["commands"],1):
                walk.step(int(action))
                pos=walk.env.position
                locations.setdefault(pos,step)
                if not record["success"] and grid[pos[1]][pos[0]]==".":
                    visited.setdefault(pos,(j,step))
            require(walk.record()==record,"First quartet changed")
            hits.append(locations)
        for low,high in reg["bands"]:
            possible=[p for p in visited if low<=forward[p]<=high]
            random.Random(f"E103-achieved/{tid}/{high}").shuffle(possible)
            for cell in possible:
                j,n=visited[cell]
                moves=group["rides"][j]["commands"][:n]
                new=relocate(row,"B",cell,forward[cell],"achieved")
                if new is not None and physical(new,moves):
                    break
            else:
                continue
            goals[f"d{high}"].append(new)
            goal=new["task_id"]
            sources[goal]=dict(task=tid,group=group["group"],ride=j,first_hit=n,geometric=forward[cell],
                off_geodesic=forward[cell]+reverse[cell]>forward[end],terminal=group["rides"][j]["status"],audit_commands=moves)
            by_family[row["family"]]+=1
            # All four original tapes are eligible, including a native success that crosses the new B.
            wins=[]
            for member,positions in enumerate(hits):
                if cell not in positions:
                    continue
                steps=positions[cell]
                actions=group["rides"][member]["commands"][:steps]
                relabeled=course.CourseRide(new)
                for t,action in enumerate(actions,1):
                    require(bool(relabeled.step(int(action))[1])==(t==steps),"Relabel stopped early")
                rec=relabeled.record()
                require(rec["success"] and rec["commands"]==actions,"Not a true relabeled win")
                wins.append((steps,group["group"],member,rec))
            positives+=len(wins)
            n,g,j,r=min(wins,key=lambda v:v[:3])
            best[goal]=dict(parent=tid,group=g,ride=j,commands=r["commands"],actual_return=r["actual_return"])
    return dict(covered=len(first),unseen=sorted(native.keys()-first.keys()),first={k:v["group"] for k,v in first.items()},
         counts={k:len(v) for k,v in goals.items()},wins=positives,parents=len({r["parent"] for r in best.values()}),
         family=dict(by_family),bank=goals,sources=sources,best=best)


def original_achieved(native,course):
    tape=archive_rows("r2")
    old=achieved(native,tape,course)
    require(old["bank"]==read(pinned(ACHIEVED/"train.json")) and
            old["sources"]==read(pinned(ACHIEVED/"sources.json")),"Historical goals changed")
    meta=read(pinned(F/"achieved-elite/data-registration.json"))
    require(len(old["best"])==1865 and sorted(old["best"])==meta["tasks"] and old["wins"]==meta["wins"],"Old counts")
    file=ROOT/"assess-inputs.zip"
    require(digest(file)==EXTRA,"Changed secondary receipts")
    winners={}
    with zipfile.ZipFile(file) as z:
        prefix="results/E-0103/return-pretraining/"
        data=z.read(prefix+"data.json")
        require(sha(data)==meta["prior_replay"],"Return bank")
        for i,v in enumerate(json.loads(data)["shards"]):
            raw=z.read(prefix+f"shards/{i:02}.json")
            require(sha(raw)==v["manifest"],"Receipt changed")
            for tid,parent,g,j,n,status,reward in json.loads(raw)["rides"]:
                if tid not in old["best"] or status!="SUCCESS":
                    continue
                candidate=(n,g,j,parent,reward)
                if tid not in winners or candidate[:3]<winners[tid][:3]:
                    winners[tid]=candidate
    require(len(winners)==1865,"Missing receipts")
    for tid,(n,g,j,parent,reward) in winners.items():
        require(old["best"][tid]==dict(parent=parent,group=g,ride=j,
            commands=tape[g-1]["rides"][j]["commands"][:n],actual_return=reward),"Selected tapes do not match")
    return old


def short(change):
    return {k:v for k,v in change.items() if k!="ids"}


def select(trial):
    engine=load_original()
    native={r["task_id"]:r for r in engine.pools["native"]}
    candidates,old=check_w28(native)
    print("reconstructed W28",len(old),flush=True)
    master=original_achieved(native,engine.course)
    print("reconstructed A26",len(master["best"]),master["wins"],flush=True)
    bind(DIR/"baseline.json",dict(native=sha(pack(old)),achieved=sha(pack(master)),size=len(old),
                                  tasks=len(master["best"]),wins=master["wins"],sources=Counter(r["source_branch"] for r in old.values())))
    if trial=="history":
        return
    if trial=="confirmed":
        proof=read(ROOT/"verification.json")
        require(proof["exact_all_recorded_states"] and proof["exact_groups"],"Need matched pair")
    log=inspect_branch("A")
    if trial=="confirmed":
        require(log.frames[-1].key==proof["heads"][0],"Not the verified branch")
    tape=list(contents(log))
    primary={f.receipt["budget"]:f.end["groups"] for f in log.frames if f.receipt["closed"]}
    first=native_choices(native,(BRANCH, tape[:primary[393216]]))
    second=native_choices(native,(R2,tape[:primary[720896]]))
    alternatives=dict(only_first={BRANCH:first},only_r2={R2:second},both={BRANCH:first,R2:second},
                      neither={BRANCH:{},R2:{}},without_first={BRANCH:{}},without_r2={R2:{}})
    if len(tape)>=4641:
        alternatives["equal_groups"]={BRANCH:native_choices(native,(BRANCH,tape[:2660])),
            R2:native_choices(native,(R2,tape[:4641]))}
    if primary[720896]!=len(tape):
        alternatives["extended"]={BRANCH:first,R2:native_choices(native,(R2,tape))}
    comparison={}
    for name,pair in alternatives.items():
        new=merge(candidates,pair)
        delta=changes(old,new)
        delta["selected_sources"]=Counter(r["source_branch"] for r in new.values())
        comparison[name]=delta
        print(name,{k:delta[k] for k in ("n_after","added","missing","changed_moves","different_returns")},flush=True)
    main=merge(candidates,alternatives["both"])
    targets=achieved(native,tape[:primary[720896]],engine.course)
    a26=changes(master["best"],targets["best"])
    old_parents={r["parent"] for r in master["best"].values()}
    new_parents={r["parent"] for r in targets["best"].values()}
    details=dict(old_native=len(old),native=len(main),old_relabel=len(old_parents),relabel=len(new_parents),
                 old_union=len(set(old)|old_parents),union=len(set(main)|new_parents),
                 parents_only_via_relabel=len(new_parents-main.keys()),coverage=targets["covered"],
                 missing=targets["unseen"],old_bands=master["counts"],bands=targets["counts"],
                 old_winning_tapes=master["wins"],winning_tapes=targets["wins"])
    print("A26",short(a26),{k:v for k,v in details.items() if k!="missing"},flush=True)
    dest=DIR/trial
    bind(dest/"native.json",main)
    bind(dest/"relabeled.json",targets)
    report=dict(script=digest(Path(__file__)),trial=trial,head=log.frames[-1].key,
        interpretation="Original 82 other branch prefixes held fixed. No downstream predictions or parameter updates.",
        B12=MAN["donor"]["sha256"],group_limits=primary,archive=digest(DIR/"baseline.json"),
        new_native=digest(dest/"native.json"),new_goals=digest(dest/"relabeled.json"),
        native=comparison,achieved=a26,details=details)
    if targets["covered"]<960 and primary[720896]<len(tape):
        expanded=achieved(native,tape,engine.course)
        report["extended_achieved"]=dict(covered=expanded["covered"],unseen=expanded["unseen"],
              delta=changes(master["best"],expanded["best"]))
        bind(dest/"extended-relabeled.json",expanded)
    if "equal_groups" in alternatives:
        # A first quartet is a function of its prefix. Never use later groups to fill an earlier budget.
        eligible=targets if targets["covered"]==len(native) else (
            expanded if primary[720896]<len(tape) else None)
        if eligible is None or max(eligible["first"].values())>4641:
            eligible=achieved(native,tape[:4641],engine.course)
        require(max(eligible["first"].values())<=4641,"Late first quartet")
        n_equal=merge(candidates,alternatives["equal_groups"])
        p_equal={r["parent"] for r in eligible["best"].values()}
        unsampled=set(targets["unseen"])
        missing_at_budget=set(a26["ids"]["lost"])
        omitted_by_exposure={k for k,v in master["best"].items() if v["parent"] in unsampled}
        require(omitted_by_exposure<=missing_at_budget,"Missing parent attribution")
        bind(dest/"groups-native.json",n_equal)
        bind(dest/"groups-relabeled.json",eligible)
        report["equal_groups_achieved"]=dict(groups=[2660,4641],commands=[tape[n-1]["commands"] for n in (2660,4641)],
              covered=eligible["covered"],last_first=max(eligible["first"].values()),
              first_quartet_order_identical=master["first"]==eligible["first"],
              wins=eligible["wins"],native_parents=len(p_equal),union=len(set(n_equal)|p_equal),bands=eligible["counts"],
              native_digest=digest(dest/"groups-native.json"),goals_digest=digest(dest/"groups-relabeled.json"),
              delta=changes(master["best"],eligible["best"]))
        report["budget_lost_goals"]=dict(unseen_parent=len(omitted_by_exposure),
              seen_parent=len(missing_at_budget-omitted_by_exposure))
    bind(dest/"impact.json",report)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("target",choices=["history","preview","confirmed"])
    select(cli.parse_args().target)
