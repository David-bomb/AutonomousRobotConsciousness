"""Послеблочная проверка фазы 64 без соединения с обучающим процессом."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"service-skills-v1"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def measure(folder,report,validation,train):
    cfg=report["config"]
    s=read(folder/"summary.json")
    assert s["config"]==cfg and cfg["study"]==digest(OUT/"registration.json")
    held=read(folder/"skills-200.json")
    assert held["weights"]==s["weights"]==digest(folder/"weights.pt")==report["weights"]
    assert held["bank"]==digest(OUT/"validation.json")
    counts=defaultdict(Counter)
    details=defaultdict(Counter)
    assert len(held["tapes"])==len(validation)==200
    for v in held["tapes"]:
        x=validation[v["name"]]
        expected=x["required"]
        assert v["steps"]==len(v["commands"]) and v["success"]==(v["status"]=="SUCCESS")
        assert v["shortest"]==x["feasible_length"]
        kind=x["family"].removeprefix("svc1-")
        ok=int(v["success"] and v["services"]==expected)
        readings=dict(n=1,qualified=ok,wins=v["success"],visited=int(bool(v["services"])),
                      order=int(v["services"]==expected),shortest=int(ok and v["steps"]==v["shortest"]),
                      commands=v["steps"],bumps=v["bumps"],reward=v["actual_return"])
        for label in ("all",kind,"required" if expected else "optional","level-"+str(x["band"])):
            counts[label].update(readings)
        details[str(x["band"]),kind].update(readings)
    assert {v["name"] for v in held["tapes"]}==set(validation)
    for (level,kind),c in details.items():
        raw=report["service"][level][kind]
        assert c["n"]==raw["n"]==10
        assert (c["qualified"],c["wins"],c["visited"],c["shortest"])==(
            raw["qualified"],raw["success"],raw["visited"],raw["clean_shortest"])
    training=defaultdict(Counter)
    unique=defaultdict(set)
    with (folder.parent/"groups.jsonl").open(encoding="utf-8") as file:
        for i in range(s["groups"]):
            g=json.loads(next(file))
            assert g["group"]==i+1 and len(g["rides"])==cfg["group"]
            task=g["task"]
            k=train[task]
            assert k=="native" or cfg["arm"]!="original"
            values=[t["actual_return"] for t in g["rides"]]
            assert sum(t["success"] for t in g["rides"])==g["wins"]
            for label in ("all",k):
                unique[label].add(task)
                training[label].update(groups=1,rides=len(values),wins=g["wins"],no_finish=int(g["wins"]==0),
                    varied=int(g["varying"]),reward=sum(values),retries=int(g["kind"]=="retry"),
                    commands=sum(len(t["commands"]) for t in g["rides"]))
    for label,t in training.items():
        t["tasks"]=len(unique[label])
    a=read(folder/"tape-audit.json")
    assert training["all"]["commands"]==g["commands"]==report["commands"]==s["commands"]
    assert training["all"]["tasks"]==a["distinct_tasks"]==a["distinct_geometries"]
    assert training["all"]["varied"]==a["train"]["varied"] and g["updates"]==s["updates"]
    d=read(folder/"dev/rides.json")
    assert len({x["name"] for x in d})==len(d)==100 and sum(x["status"]=="SUCCESS" for x in d)==s["dev"]
    return dict(folder=report["folder"],weights=s["weights"],arm=cfg["arm"],budget=cfg["budget"],
                before=s["initial_dev"],dev=s["dev"],skills=s["skills"],updates=s["updates"],
                band=cfg["band"],prefix=cfg["prefix"],validation=counts,training=training)


def main():
    release=read(OUT/"registration.json")
    assert all(digest(ROOT/file)==value for file,value in release["files"].items())
    val={x["name"]:x for group in read(OUT/"validation.json").values() for x in group}
    train={x["task_id"]:k for k,group in read(OUT/"train-pools.json").items() for x in group}
    assert len(train)==1960 and len(val)==200 and not {x["task_id"] for x in val.values()}&train.keys()
    points=[]
    for i in range(7):
        path=OUT/f"comparison-{i:02d}.json"
        if not path.exists(): break
        comp=read(path)
        spec=comp["spec"]
        result=[]
        arms={"original","balanced"} | ({"progressive"} if i==0 else set())
        for point in comp["points"]:
            c=point["config"]
            assert c["source_weights"]==release["donors"][spec[0]]["sha"]
            assert [c["method"],c["group"],c["seed"]]==spec[1:]
            folder=ROOT/point["folder"]
            assert folder.parent.parent==OUT/"runs" and point==read(folder/"service-report.json")
            result.append(measure(folder,point,val,train))
        assert {p["arm"] for p in result}==arms and len({p["before"] for p in result})==1
        for arm in sorted(arms):
            chosen=[p for p in result if p["arm"]==arm]
            assert [p["budget"] for p in chosen]==release["budgets"]
            p=chosen[-1]
            print(spec[0],spec[3],arm,p["dev"],p["validation"]["required"]["qualified"],
                  p["validation"]["optional"]["qualified"],p["training"]["all"]["tasks"])
        points.append(dict(spec=spec,points=result,comparison=digest(path)))
    if len(points)==7 and (OUT/"complete.json").exists():
        check=read(OUT/"complete.json")
        assert check["registration"]==digest(OUT/"registration.json")
        assert [x["sha"] for x in check["records"]]==[p["comparison"] for p in points]
        out=OUT/"verified-comparisons.json"
        report=dict(code=digest(Path(__file__)),complete=digest(OUT/"complete.json"),results=points)
        if out.exists(): assert read(out)==report
        else:
            with out.open("x",encoding="utf-8") as f:
                json.dump(report,f,indent=2,ensure_ascii=False)
                f.write("\n")


if __name__=="__main__":
    main()
