"""Независимая сверка завершённых блоков. До terminal зачётные исходы закрыты."""
from collections import Counter
import math
import os
from common import BUDGET, HERE, SIZES, VAL_N, digest, event, lines, read, save

def expected_return(row):
    if row["status"]!="SUCCESS":
        return 0.
    x=len(row["commands"])/(row["w"]+row["h"])
    p=math.sqrt(x) if x<=1 else 1+(x-1)/2+(max(0.,x-3)**2)/8
    return 1-min(.15,.01*p)

def qualify(ride,row):
    if ride["status"]!="SUCCESS":
        return False
    stage=row["stage"]
    if stage==1:
        return ride["steps"]<=row["shortest"]+1
    if stage==2 and "junction" in row:
        return ride["first_arm"] is True
    if stage in (4,5):
        if row["group"]>=2:
            return ride["services"]==row["required"]
        return "".join(s for s in ride["services"] if s in row["required"])==row["required"]
    return True

def gate(stage,rows,by_name):
    good=[by_name[r["name"]] for r in rows if qualify(r,by_name[r["name"]])]
    groups=Counter(r["group"] for r in good)
    if stage==1:
        return len(good)==16
    if stage==2:
        return len(good)>=14 and sum(groups[g] for g in range(8,16))==8
    if stage==3:
        return (len(good)>=16 and all(groups[g]>=2 for g in range(6))
                and len({tuple(r["bypass_direction"]) for r in good})==4)
    if stage in (4,5):
        return len(good)>=17 and min(groups[g] for g in range(4))>=4
    return len(good)>=9

def main():
    manifest=read(HERE/"matrix.json")
    configs=manifest["configs"]
    assert len(configs)==len({r["id"] for r in configs})==80
    train={r["name"]:r for r in lines(HERE/"data/train.jsonl")}
    stagebank={r["name"]:r for r in lines(HERE/"data/stage.jsonl")}
    assert set(train).isdisjoint(stagebank)
    reg=HERE/"audit-series-registration.json"
    if not reg.exists():
        save(reg,dict(id="C95-AUDIT",matrix=digest(HERE/"matrix.json"),device="CPU",
                      code=digest(HERE/"audit_series.py"),rules=digest(HERE/"gate-protocol.md"),
                      scope="finished train/stage traces; sealed official results only after terminal"))
        event("C95-AUDIT","Регистрация сверки лент","Повторный подсчёт возвратов, охвата, квалификации и решений по завершённым лентам. Сверка не создаёт заездов.",reg)
    report=[]
    action=[]
    raw_diffs=[]
    for cfg in configs:
        base=HERE/"runs"/cfg["id"]
        for folder in sorted(base.glob("s*-n*")):
            result=folder/"train-result.json"
            if not result.exists():
                continue
            info=read(folder/"registered.json")
            res=read(result)
            allowed=set(info["current"])|set(info["review"])
            assert allowed<=set(train) and res["weights"]==digest(folder/"weights.pt")
            episodes=lines(folder/"train.jsonl")
            visited={r["name"] for r in episodes}
            assert set(info["current"])<=visited<=allowed
            assert sum(len(r["commands"]) for r in episodes)==res["commands"]>=BUDGET
            assert all(len(r["commands"])==r["steps"] and set(r["commands"])<=set("01234567")
                       and math.isclose(r["actual_return"],expected_return(r),abs_tol=1e-10)
                       for r in episodes)
            entry=dict(id=info["id"],coverage=len(visited),commands=res["commands"],
                       updates=res["updates"],finishes=res["successes"],trips=len(episodes),
                       reward_nonzero_fraction=res["nonzero_fraction"],cap=res["reached_cap"],
                       win_penalty_quantiles=res["success_penalty_quantiles"])
            assert entry["finishes"]==sum(r["status"]=="SUCCESS" for r in episodes)
            check=folder/"stage/result.json"
            if check.exists():
                summary=read(check)
                groups={}
                records=lines(folder/"stage/rides.jsonl")
                for r in records:
                    row=stagebank[r["name"]]
                    assert math.isclose(r["actual_return"],expected_return(r),abs_tol=1e-10)
                    groups.setdefault(row["stage"],[]).append(r)
                    if qualify(r,row)!=r["qualified"]:
                        raw_diffs.append(dict(block=entry["id"],map=row["name"],correct=qualify(r,row)))
                stages=range(1,7) if cfg["schedule"]=="mixed" else [info["stage"]]
                assert sorted(groups)==list(stages)
                corrected={}
                for s in stages:
                    assert {r["name"] for r in groups[s]}=={k for k,v in stagebank.items() if v["stage"]==s}
                    assert len(groups[s])==VAL_N[s-1]
                    corrected[s]=gate(s,groups[s],stagebank)
                    if corrected[s]!=summary["stages"][str(s)]:
                        action.append(dict(block=entry["id"],stage=s,actual=corrected[s],
                                           requires_continuation=cfg["schedule"]=="adaptive"))
                entry.update(stage_qualified=sum(qualify(r,stagebank[r["name"]]) for r in records),
                             stage_finishes=summary["successes"],gates=corrected)
            report.append(entry)
    dest=HERE/"coverage-audit.json"
    save(dest,dict(registered=digest(reg),blocks=report,qualification_corrections=raw_diffs,
                   promotion_discrepancies=action,finished_configs=sum((HERE/"runs"/c["id"]/"result.json").exists() for c in configs)))
    print(f"{len(report)} finished training blocks, {len(raw_diffs)} corrected trips, {len(action)} gate discrepancies")

if __name__=="__main__":
    main()
