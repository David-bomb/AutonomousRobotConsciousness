"""Независимая сверка бюджетов, разбиений и наград по записанным эпизодам."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUNS=HERE/"runs"


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8") as file:
        yield from (json.loads(l) for l in file)


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_cost(t, scale, version):
    alpha=.005 if version=="half" else .01
    knee=4 if version=="late" else 3
    c=.25 if version=="curve" else .125
    x=t/scale
    if x<=1:
        y=math.sqrt(x)
    elif x<=knee:
        y=1+.5*(x-1)
    else:
        dx=x-knee
        y=(1+.5*(knee-1))+.5*dx+c*dx*dx
    return min(.15,alpha*y)


def check(records, permitted, version, partial=False):
    totals=Counter()
    visited=set()
    worst=0.
    for r in records:
        name=r["name"]
        assert name in permitted and r["reward"]==version
        w,h,family=permitted[name]
        assert (r["w"],r["h"],r["family"])==(w,h,family)
        t=r["steps"]
        assert set(r["commands"])<=set("01234567") and len(r["commands"])==t
        cost=reference_cost(t,w+h,version)
        if partial:
            assert r["status"]=="RUNNING"
        else:
            assert r["status"] in ("SUCCESS","LIMIT","EMPTY","BROKEN")
        assert r["success"]==int(r["status"]=="SUCCESS")==r["bonus"]
        assert 0<r["coverage"]<=1 and 0<=r["stale"]<=t and 0<=r["bumps"]<=t
        assert r["refuels"]+r["repairs"]<=t-r["bumps"]
        worst=max(worst,abs(cost-r["penalty"]),abs(r["bonus"]-cost-r["actual_return"]))
        totals.update(steps=t,episodes=1,successes=r["success"])
        visited.add(name)
    assert worst<1e-8
    return totals,visited,worst


def bank(path):
    return {r["name"]:(len(r["grid"][0]),len(r["grid"]),r["family"]) for r in rows(path)}


def describe_subsets():
    path=HERE.parent/"E-0093/data/train.jsonl"
    split=read(RUNS/"C94-BASE/subsets.json")
    assert filehash(path)==split["bank"]
    maps={r["name"]:r for r in rows(path)}
    by_size={}
    previous=set()
    for size,names in sorted(split["splits"].items(),key=lambda item:int(item[0])):
        shapes,stations,families=Counter(),Counter(),Counter()
        assert len(names)==len(set(names))==int(size) and previous<=set(names)
        previous=set(names)
        for name in names:
            row=maps[name]
            grid=row["grid"]
            cells="".join(grid)
            shapes[f"{len(grid[0])}x{len(grid)}"]+=1
            stations[f"{cells.count('F')},{cells.count('R')}"]+=1
            families[row["family"]]+=1
        assert len(families)==10 and set(families.values())=={int(size)//10}
        by_size[size]=dict(families=families,dimensions=dict(sorted(shapes.items())),
                           counts_F_R=dict(sorted(stations.items())))
    return dict(train_sha=split["bank"],subset_seed=split["seed"],subsets=by_size)


def verify(run):
    p=RUNS/run
    cfg=read(p/"config.json")
    result=read(p/"result.json")
    train=bank(HERE.parent/"E-0093/data/train.jsonl")
    dev=bank(HERE.parent/"E-0018/data/dev.jsonl")
    members=read(RUNS/"C94-BASE/subsets.json")["splits"][str(cfg["size"])]
    assert members==cfg["members"] and len(set(members))==cfg["size"]
    allowed={m:train[m] for m in members}
    families=Counter(r[-1] for r in allowed.values())
    assert len(families)==10 and set(families.values())=={cfg["size"]//10}
    assert not (train.keys() & dev.keys())
    a,unique,err=check(rows(p/"episodes.jsonl"),allowed,cfg["reward"])
    b,incomplete,e2=check(rows(p/"partial.jsonl"),allowed,cfg["reward"],True)
    assert a["steps"]+b["steps"]==cfg["budget"]==result["steps"]
    assert a["episodes"]==result["train"]["episodes"] and len(unique)==result["train"]["maps"]
    assert a["successes"]==result["train"]["successes"]
    assert filehash(p/"initial.pt")==cfg["initial_hash"]
    assert result["updates"]>0 and result["output_bias_change"]>0
    checkpoints=[]
    for tag in ["initial"]+[c["tag"] for c in result["checkpoints"]]:
        permap=list(rows(p/(tag+"-dev.jsonl")))
        totals,names,e=check(permap,dev,cfg["reward"])
        assert totals["episodes"]==len(names)==(8 if cfg["pilot"] else 100)
        dev_summary=result["initial_dev"] if tag=="initial" else next(c["dev"] for c in result["checkpoints"] if c["tag"]==tag)
        assert totals["successes"]==dev_summary["successes"] and totals["steps"]==dev_summary["steps"]
        checkpoints.append(dict(tag=tag,hash=filehash(p/(tag+".pt")),dev=totals["successes"]))
        err=max(err,e)
    return dict(run=run,physical_commands=result["steps"],completed_commands=a["steps"],
                partial_commands=b["steps"],completed_episodes=a["episodes"],partial_episodes=b["episodes"],
                used_maps=len(unique|incomplete),budget=cfg["budget"],reward_error=max(err,e2),
                checkpoints=checkpoints,sha256=filehash(p/"result.json"))


def dev_records(run, tag=None):
    if tag is None:
        tag=read(RUNS/run/"result.json")["selected"]
    return {r["name"]:r for r in rows(RUNS/run/(tag+"-dev.jsonl"))}


def reward_indicators(records):
    rides=list(records.values())
    assert len(rides)==100
    large=sorted(r["w"]+r["h"] for r in rides)[75]
    return dict(half=-sum(not r["success"] and r["steps"]<=r["w"]+r["h"] for r in rides),
                curve=-sum(not r["success"] and r["stale"]>=r["w"]+r["h"] and r["penalty"]<.15 for r in rides),
                late=sum(r["success"] for r in rides if r["w"]+r["h"]>=large),
                large=large,coverage=sum(r["coverage"] for r in rides)/100,
                finishes=sum(r["success"] for r in rides))


def reward_signals(run):
    start,selected=dev_records(run,"initial"),dev_records(run)
    a,b=reward_indicators(start),reward_indicators(selected)
    return dict(half=b["half"]<a["half"] and b["coverage"]<a["coverage"] and b["finishes"]<=a["finishes"],
                curve=b["curve"]<0,
                late=any(r["success"] and not selected[k]["success"] and r["w"]+r["h"]>=b["large"]
                         and r["steps"]>=3*(r["w"]+r["h"]) for k,r in start.items()))


def check_reward_pair(pair, base, version):
    old,new=pair["control"],pair["variant"]
    old_cfg,new_cfg=(read(RUNS/name/"config.json") for name in (old,new))
    for field in ("method","encoder","budget","seed","members","initial_hash","code"):
        assert old_cfg[field]==new_cfg[field], (old,new,field)
    assert old_cfg["reward"]=="base" and new_cfg["reward"]==version
    a,b=dev_records(old),dev_records(new)
    assert a.keys()==b.keys()
    gained=sorted(k for k in a if b[k]["success"]>a[k]["success"])
    lost=sorted(k for k in a if b[k]["success"]<a[k]["success"])
    before,after=reward_indicators(a)[version],reward_indicators(b)[version]
    assert gained==sorted(pair["gained"]) and lost==sorted(pair["lost"])
    assert (before,after)==(pair["before"],pair["after"])
    assert pair["supports"]==((len(gained),after)>(len(lost),before))
    seed=new_cfg["seed"]
    records=read(HERE/"registrations"/f"{base}-RESCORE-{version.upper()}-{seed}-result.json")["rows"]
    from itertools import chain
    originals=chain((("train",r) for r in rows(RUNS/old/"episodes.jsonl")),(("dev",r) for r in a.values()))
    for values,(split,r) in zip(records,originals,strict=True):
        assert values[:4]==[split,r["name"],r["steps"],r["success"]]
        assert abs(values[4]-r["penalty"])<1e-12
        assert abs(values[5]-reference_cost(r["steps"],r["w"]+r["h"],version))<1e-12


def completion():
    evaluation=HERE.parent/"E-0020/evaluation"
    register=HERE/"registrations"
    split_hash="a68db774fa4cc01b436c745358880e1a13b2a58a70645e20645dd6742c8e929b"
    release_dir=HERE.parent/"E-0093"
    manifest_path=release_dir/"data/manifest.json"
    release=read(release_dir/"release-check.json")
    manifest=read(manifest_path)
    assert filehash(manifest_path)==release["manifest_sha256"]
    assert filehash(release_dir/"data/train.jsonl")==release["train_sha256"]==manifest["train"]["sha256"]
    assert filehash(HERE.parent/"E-0018/data/dev.jsonl")==manifest["dev"]["sha256"]
    assert manifest["val"]["sha256"]==split_hash
    assert [manifest[k]["rows"] for k in ("train","dev","val")]==[1000,100,100]
    assert all(release[k]==0 for k in ("train_dev_intersections","train_val_intersections","train_test_intersections"))
    stop=read(HERE/"stop.json") if (HERE/"stop.json").exists() else {}
    audit=RUNS/"C94-AUDIT"
    sizes=(200,10,50,100,500,700,1000)
    methods=("Q","SARSA","PPO","REINFORCE")
    ordered=[f"C94-{size}-{method}" for size in sizes for method in methods]
    matrix=set(ordered)
    done={p.parent.name for p in RUNS.glob("*/result.json") if (p.parent/"config.json").exists()}
    completed_attempt={}
    rankings={}
    for name in done:
        assert read(audit/(name+".json"))["sha256"]==filehash(RUNS/name/"result.json")
        trace_check=read(RUNS/"C94-TRACE-PHYS"/(name+".json"))
        assert trace_check["matched"] and trace_check["result_sha256"]==filehash(RUNS/name/"result.json")
        if stop:
            for source,info in trace_check["sources"].items():
                assert filehash(RUNS/name/source)==info["sha256"]
        cfg=read(RUNS/name/"config.json")
        if cfg["pilot"]:
            continue
        spec=read(register/(name+".json"))
        logical=spec.get("logical_run",name)
        assert logical not in completed_attempt, ("duplicate complete run", logical)
        completed_attempt[logical]=name
        for field in ("run","method","size","seed","reward","encoder","budget"):
            assert cfg[field]==spec[field], (name,field)
        assert cfg["code"]==spec["source_sha"] and cfg["subset_manifest"]==spec["splits_sha"]
        result=read(RUNS/name/"result.json")
        assert [p["step"] for p in result["checkpoints"]]==spec["checkpoints"][1:]
        def rank_point(point):
            dev=point["dev"]
            return (dev["successes"],dev["coverage"],-dev["bump_rate"])
        selected=max(result["checkpoints"],key=rank_point)
        assert selected["tag"]==result["selected"]
        rankings[name]=rank_point(selected)
    val={}
    triggers=dict(half=None,late=None,curve=None)
    for size in sizes:
        names=[f"C94-{size}-{m}" for m in methods]
        if not all(n in completed_attempt for n in names):
            continue
        block=[completed_attempt[n] for n in names]
        signals={run:reward_signals(run) for run in block}
        for version in triggers:
            eligible=[n for n in block if signals[n][version]]
            if not triggers[version] and eligible:
                triggers[version]=max(eligible,key=rankings.__getitem__)
    for path in register.glob("*-decision.json"):
        decision=read(path)
        base=decision["first"]["control"]
        version=read(RUNS/decision["first"]["variant"]/"config.json")["reward"]
        check_reward_pair(decision["first"],base,version)
        if decision["second"]:
            check_reward_pair(decision["second"],base,version)
        assert bool(decision["second"])==decision["first"]["supports"]
        assert decision["accepted"]==bool(decision["second"] and decision["second"]["supports"])
    reference_order=None
    expected_moves={"NORTH","EAST","SOUTH","WEST","NE","SE","SW","NW"}
    for spec_path in sorted(register.glob("C94-V-*.json")):
        spec=read(spec_path)
        name=spec["run"][6:].lower()
        if not stop:
            decision=HERE/"thresholds"/spec_path.name
            if decision.is_file():
                val[name]=(spec["candidate"],read(decision)["threshold_reached"])
            continue
        official=evaluation/"runs"/("c94-"+name)
        if not (official/"complete.json").is_file():
            continue
        summary=read(official/"complete.json")
        trace=list(rows(official/"outcomes.jsonl"))
        model=RUNS/spec["candidate"]
        weights=model/(read(model/"result.json")["selected"]+".pt")
        registered=read(official/"registered.json")
        assert filehash(weights)==spec["weights"]==registered["spec"]["files"]["frozen.pt"]
        assert filehash(official/"registered.json")==summary["registered_sha256"]
        assert filehash(official/"outcomes.jsonl")==summary["outcomes_sha256"]
        assert summary["validation_sha256"]==spec["validation_sha"]==split_hash
        assert registered["candidate"]==summary["candidate"]==official.name
        assert filehash(official/"snapshot/bundle/frozen.pt")==spec["weights"]
        assert filehash(official/"snapshot/bundle/policy_impl.py")==spec["policy"]==registered["spec"]["files"]["policy_impl.py"]
        assert summary["manifest_sha256"]==registered["spec"]["manifest_sha256"]==filehash(evaluation.parent/"split/manifest.json")
        assert len(trace)==len({r["name"] for r in trace})==100
        order=[(r["name"],r["family"]) for r in trace]
        if reference_order is None:
            reference_order=order
        assert order==reference_order
        for index,row in enumerate(trace,1):
            raw=rows(official/f"map-{index:03d}.jsonl")
            header=next(raw)
            assert index==row["index"]==header["index"]
            assert (header["name"],header["family"])==(row["name"],row["family"])
            assert list(raw)==row["commands"] and set(row["commands"])<=expected_moves
        if name.isdecimal():
            members=[completed_attempt[f"C94-{name}-{m}"] for m in methods]
            assert spec["candidate"]==max(members,key=rankings.__getitem__)
        assert Counter(r["family"] for r in trace)=={family:10 for family in summary["by_family"]}
        assert all(r["steps"]==len(r["commands"]) and r["success"]==int(r["status"]=="SUCCESS") for r in trace)
        families={family:sum(r["success"] for r in trace if r["family"]==family) for family in summary["by_family"]}
        assert families==summary["by_family"] and sum(families.values())==summary["score"]
        val[name]=(spec["candidate"],summary["score"])
    reason=stop.get("reason")
    if reason=="threshold":
        assert any(model==stop["model"] and score>=86 for model,score in val.values())
    if reason=="exhausted":
        assert matrix<=completed_attempt.keys() and all(score<86 for _,score in val.values())
        assert set(val)=={"200","10","50","100","500","700","1000","repeat","additional"}
        for version,run in triggers.items():
            if run:
                assert run+"-"+version.upper()+"-9404" in completed_attempt
        winners=sorted((completed_attempt[n] for n in ordered),key=rankings.__getitem__,reverse=True)[:2]
        repeats=[completed_attempt[n+"-SEED2"] for n in winners]
        assert val["repeat"][0]==max(repeats,key=rankings.__getitem__)
        assert winners[0]+"-HALF-9404" in completed_attempt
        additional={completed_attempt[winners[0]+"-POOL"]}
        for variant in done:
            cfg=read(RUNS/variant/"config.json")
            if cfg["reward"]!="base" and cfg["seed"]==9404:
                additional.add(variant)
                decision=read(register/(variant+"-decision.json"))
                assert decision["first"]["variant"]==variant
                if decision["first"]["supports"]:
                    assert decision["second"]["variant"] in done and decision["second"]["control"] in done
                assert decision["accepted"]==bool(decision["second"] and decision["second"]["supports"])
        assert val["additional"][0] in additional
        assert rankings[val["additional"][0]]==max(rankings[n] for n in additional)
    finished=matrix&completed_attempt.keys()
    return dict(stop=reason,closed_cells=len(finished),remaining=sorted(matrix-finished),
                verified_training_runs=len(done),verified_validation=val,
                first_eligible_by_reward=triggers,
                dataset_release_sha256=filehash(release_dir/"release-check.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",nargs="?")
    parser.add_argument("--completion",action="store_true")
    args=parser.parse_args()
    if args.completion:
        state=completion()
        if state["stop"]:
            target=RUNS/"C94-AUDIT/completion.json"
            target.write_text(json.dumps(state,indent=2),encoding="utf-8")
        print(json.dumps(state,ensure_ascii=False))
    elif args.run:
        print(json.dumps(verify(args.run),ensure_ascii=False,indent=2))
    else:
        audit=HERE/"runs/C94-AUDIT"
        audit.mkdir(exist_ok=True)
        subsets=audit/"subsets-summary.json"
        distribution=describe_subsets()
        if subsets.exists():
            assert read(subsets)==distribution
        else:
            with subsets.open("x",encoding="utf-8") as file:
                json.dump(distribution,file,indent=2)
        for path in sorted(RUNS.glob("*/config.json")):
            p=path.parent
            if not (p/"result.json").is_file():
                continue
            target=audit/(p.name+".json")
            if target.is_file():
                assert read(target)["sha256"]==filehash(p/"result.json")
            else:
                report=verify(p.name)
                with target.open("x",encoding="utf-8") as file:
                    json.dump(report,file,indent=2)
                print(report["run"],report["physical_commands"],report["used_maps"],report["reward_error"])
        from trace_physics import main as verify_command_sequences
        verify_command_sequences()

