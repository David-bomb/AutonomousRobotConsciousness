"""Audit legacy dev action logs and pair outcomes on identical physical scenarios."""
import argparse
from collections import Counter
from pathlib import Path
import json
from statistics import median

from evaluate import HERE, RESULTS, BANKS, MODELS, banks, digest, path_for, replay, persist, object_hash

def load_condition(cond, rows):
    label,_,period=cond.rsplit("-",2)
    entries=[]
    lock=json.loads((HERE/cond/"lock.json").read_bytes())
    for src in rows:
        item=json.loads(path_for(src,cond).read_bytes())
        assert item["split"]==src["split"] and item["id"]==src["id"] and item["scenario"]==src["scenario"]
        assert item["weights"]==lock["weights"] and item["period"]==lock["period"]==int(period[1:])
        replay(src,item,item["period"])
        entries.append(item)
    return entries

def original_dev(arm, rows):
    paths={"conservative":"E-0016/prev-two/conservative/dev.json","protected":"diplom-rl80/protected-search/learned/dev.json"}
    model_hash=MODELS[arm][2]
    source=RESULTS/paths[arm]
    archive=json.loads(source.read_bytes())
    if arm=="conservative":
        assert archive["sha256"]==model_hash and archive["thresholds"]==[0.9]
        old=archive["episodes"][0]
    else:
        assert archive["model_sha256"]==model_hash
        old=archive["episodes"]
    assert len(old)==100
    for actual,prior in zip((row for row in rows if row["split"]=="dev"),old,strict=True):
        assert actual["id"]==prior["map"] and actual["geometry"]==prior["geometry"]
        assert actual["outcome"]==prior["outcome"] and actual["steps"]==prior["steps"], (arm,actual["id"])
        assert actual["actions_sha256"]==(prior.get("actions_sha256") or digest(bytes(map(int,prior["actions"])))),(arm,actual["id"])
    return {"matched_per_step_actions":100, "archived_log":paths[arm],"sha256":digest(source.read_bytes())}

def conservative_archive():
    archive=RESULTS/"verification-rl80/wave3-conservative/frozen"
    files=[p for p in archive.rglob("*") if p.is_file() and p.suffix in (".py",".cpp",".dll")]
    hashes={}
    for source in sorted(files):
        rel=source.relative_to(archive)
        old=source.read_bytes()
        live=(RESULTS.parent/rel).read_bytes()
        if source.suffix in (".py",".cpp"):
            old=old.replace(b"\r\n",b"\n")
            live=live.replace(b"\r\n",b"\n")
        assert live==old,rel
        hashes[rel.as_posix()]=digest(live)
    assert len(hashes)==24
    return hashes

def compare(original, changed):
    outcomes=Counter()
    steps=[]
    gained=[];lost=[]
    for a,b in zip(original,changed,strict=True):
        assert (a["id"],a["scenario"],a["split"])==(b["id"],b["scenario"],b["split"])
        wa=a["outcome"]=="SUCCESS";wb=b["outcome"]=="SUCCESS"
        if wa and wb:
            outcomes["both_success"]+=1
            steps.append(b["steps"]-a["steps"])
        elif wa:
            outcomes["lost"]+=1
            lost.append(a["id"])
        elif wb:
            outcomes["gained"]+=1
            gained.append(a["id"])
        else:
            outcomes["both_failed"]+=1
    return dict(total=len(original),counts=dict(outcomes),wins_change=len(gained)-len(lost),
                median_step_change_paired_success=median(steps) if steps else None,gained=gained,lost=lost)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrained",action="store_true")
    args=parser.parse_args()
    rows=banks()
    report={}
    for arm in MODELS:
        old=load_condition(arm+"-original-p1",rows)
        transfer=load_condition(arm+"-original-p2",rows)
        alt=load_condition(arm+"-retrained-p2",rows) if args.retrained else None
        evidence=dict(original_dev=original_dev(arm,old),conditions={},paired={})
        if arm=="conservative":
            evidence["matched_historical_source_files"]=conservative_archive()
        conditions={"original_period1":old,"original_period2":transfer}
        comparisons={"physics_only":(old,transfer)}
        if alt is not None:
            conditions["retrained_period2"]=alt
            comparisons["training_only"]=(transfer,alt)
        for name,items in conditions.items():
            by_split={}
            for split in BANKS:
                subset=[i for i in items if i["split"]==split]
                succ=[i for i in subset if i["outcome"]=="SUCCESS"]
                by_split[split]=dict(maps=len(subset),wins=len(succ),outcomes=dict(Counter(i["outcome"] for i in subset)),
                    successes_by_tier=dict(Counter(i["tier"] for i in succ)),median_repairs_success=median(i["repairs"] for i in succ) if succ else None)
            evidence["conditions"][name]={"weights":items[0]["weights"],"rows_sha256":object_hash(items),"splits":by_split}
            if args.retrained:
                controls=[i for i in items if i["split"]!="dev"]
                successes=[r for r in controls if r["outcome"]=="SUCCESS"]
                evidence["conditions"][name]["controls"]={
                    "checked":len(controls),"successes":len(successes),
                    "outcomes":dict(Counter(r["outcome"] for r in controls)),
                    "successes_without_repair":sum(r["repairs"]==0 for r in successes),
                    "median_repairs_success":median(r["repairs"] for r in successes) if successes else None,
                    "repairs_success_sum":sum(r["repairs"] for r in successes)
                }
        for name,(xs,ys) in comparisons.items():
            evidence["paired"][name]={split:compare([r for r in xs if r["split"]==split],[r for r in ys if r["split"]==split]) for split in BANKS}
        if args.retrained:
            evidence["paired_controls"]={name:compare([r for r in xs if r["split"]!="dev"],[r for r in ys if r["split"]!="dev"])
                                         for name,(xs,ys) in comparisons.items()}
        report[arm]=evidence
    dest=HERE/("paired-final.json" if args.retrained else "paired-transfer.json")
    persist(dest,report)
    print(dest)
    for arm,e in report.items():
        for scenario,r in e["conditions"].items():
            print(arm,scenario,[v["wins"] for v in r["splits"].values()])
        for name,r in e["paired"].items():
            print(arm,name,[(v["counts"].get("gained",0), v["counts"].get("lost",0)) for v in r.values()])

if __name__=="__main__":
    main()
