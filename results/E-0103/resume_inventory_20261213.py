"""Аудит покрытия утверждённого реестра, обеих основных очередей и подтверждений."""
from pathlib import Path
from itertools import product
from protocol import course,read,digest,DEV,HERE,SEED,LONG,METHODS,ORIGINS,SHORT
from night import key, confirmations
from service_skills_maps import OUT
from verify_series import evaluate
from resume_audit_20261213 import REPORT, compare, session79
from journal_io import rows
from review_revision import original_digest


def snapshots(root,until):
    seen=set()
    for item in rows(root/"events.jsonl"):
        if item["event"]!="measured" or item["time"]>until:
            continue
        folder=root/item["folder"]
        if folder.parent.parent!=root/"runs" or folder in seen:
            raise ValueError(f"Invalid measured snapshot: {folder}")
        seen.add(folder)
        summary=read(folder/"summary.json")
        if summary!={k:v for k,v in item.items() if k not in ("time","event","folder")}:
            raise ValueError(f"Changed measured snapshot: {folder}")
        yield folder,summary


def main():
    assert digest(DEV)==read(HERE/"data-check.json")["dev"]
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    assert len(ids["stage"])==len(ids["dev"])==100
    def validate(cfg):
        folder=HERE/"runs"/key(cfg)/str(cfg["budget"])
        s=read(folder/"summary.json")
        assert all(s["config"][k]==cfg[k] for k in cfg)
        assert s["commands"]>=cfg["budget"]
        evaluate(folder,s,ids,stages)
        return s
    def grid(queue,methods,controls):
        expected=set(product(methods,(16,32),ORIGINS))
        if controls: expected.update(product(("grpo",),(4,),ORIGINS))
        assert len(queue)==len(expected)
        assert all(x["seed"]==SEED and x["budget"]==SHORT for x in queue)
        assert {(x["method"],x["group"],x["origin"]) for x in queue}==expected
        return [validate(x) for x in queue]

    short=grid(read(HERE/"queue.json"),METHODS,True)
    choices=confirmations(short)
    assert choices==read(HERE/"confirmation-queue.json")
    long=[validate(c) for c in choices]
    ppo=read(HERE/"transfer-queue.json")["runs"]
    assert len(ppo)==2 and all(c["origin"]=="ppo" for c in ppo) and any(c["method"]=="grpo" for c in ppo)
    transfer=[validate(x) for x in ppo]
    other=grid(read(HERE/"reserve-queue.json"),("dr-grpo","stratified"),False)
    best=min(other,key=lambda r:(-r["dev"],-r["stage"],r["bumps"]))["config"]
    further=[]
    for seed in (SEED,SEED+1):
        variant=dict(best,seed=seed,budget=LONG)
        base={k:v for k,v in variant.items() if k!="reserve_source"}
        a,b=validate(dict(base,method="grpo")),validate(variant)
        further.extend([a,b])
        if b["dev"]<=a["dev"]: break
    print(len(short),len(long),len(transfer),len(other),len(further),flush=True)

    rec=read(HERE/"online-positive-replay/complete.json")
    phases,session,saved=session79()
    assert len(phases)==len({p[1] for p in phases})==79
    markers={}
    for i,(_,filename,script) in enumerate(phases,1):
        assert read(HERE/filename) is not None
        markers[i]=dict(marker=filename,receipt=digest(HERE/filename),script=script,code=original_digest(HERE/script))
    points=rec["outcomes"]
    strong=read(HERE/"online-positive-replay/selection.json")["winner"]
    assert strong=="native-long-replay010"
    cfg=read(HERE/"online-positive-replay/registration.json")
    warm=next(x["origin"] for x in points if x["origin"]!="scratch")
    expected=set(product(cfg["weights"],[warm],[SEED],cfg["short"]))
    expected.update(product(["native-long-control",strong],[warm],[SEED],cfg["long"]))
    expected.update(product([strong],["scratch"],[SEED],cfg["short"]))
    expected.update(product(["native-long-control",strong],[warm],[SEED+1],cfg["short"]+cfg["long"]))
    assert len(points)==len(expected) and {(x["arm"],x["origin"],x["seed"],x["budget"]) for x in points}==expected
    latest=read(OUT/"margin-order/complete.json")
    assert [v["budget"] for v in latest["results"]]==read(OUT/"registration.json")["budgets"]
    inventory={}
    for root in (HERE,OUT):
        results=[]
        for folder,meta in snapshots(root,session["phases"]["79"]["end"]):
            outcomes=read(folder/"dev/rides.json")
            assert {x["name"] for x in outcomes}==ids["dev"] and len(outcomes)==100
            assert meta["dev"]==sum(x["status"]=="SUCCESS" for x in outcomes)
            results.append((meta["dev"],folder))
        peak=max(s for s,_ in results)
        leaders={}
        for score,folder in results:
            if score!=peak: continue
            s=read(folder/"summary.json")
            evaluate(folder,s,ids,stages)
            if root==HERE:
                receipt=read(folder/"dev-native-cpu-replay.json")
                assert receipt["all_records_equal"] and receipt["n"]==100 and receipt["bank"]==digest(DEV)
                assert receipt["tape"]==digest(folder/"dev/rides.json") and receipt["weights"]==s["weights"] and receipt["dev"]==score
            leaders[folder.relative_to(HERE).as_posix()]=s["weights"]
        inventory[root.name]=dict(online=len(results),best=peak,leaders=leaders)
        print(root.name,len(results),peak,len(leaders),flush=True)
    target=any(v["best"]>=50 for v in inventory.values())
    compare(REPORT/"inventory.json",saved,dict(code=original_digest(Path(__file__)),roster=session["roster"],phases=markers,
          matrix=dict(short=len(short),confirmation=len(long),ppo=len(transfer),reserve=len(other),reserve_with_controls=len(further)),
          replay=len(points),order=len(latest["results"]),inventory=inventory,target=target))


if __name__=="__main__":
    main()
