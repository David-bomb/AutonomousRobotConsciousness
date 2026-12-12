"""Проверить, переносится ли выбор учебного учителя по семейству на другие карты этого семейства."""
from collections import Counter, defaultdict
from pathlib import Path
import random

from frontier_data import FOLDER
from orientation37_sources import OUT as SOURCE, BANK as OLDER
from protocol import HERE, course, digest, read
from second_policy_attribution import OUT as PUPILS

OUT = HERE/"family-teacher-selection"


def main():
    former=read(SOURCE/"result.json")
    pupils=read(PUPILS/"result.json")
    folders={"source37":SOURCE,**{k:OLDER/k for k in former["other_refs"]["train"]},
             **{k:PUPILS/k for k in pupils["outcomes"]}}
    data={s:read(FOLDER/(f+".json"))["native"] for s,f in (("train","train"),("held","probe"))}
    families=sorted({r["family"] for r in data["train"]})
    ids=defaultdict(list)
    for r in data["train"]:
        ids[r["family"]].append(r["task_id"])
    fold={}
    for f,ts in sorted(ids.items()):
        assert len(ts)==96
        shuffled=sorted(ts)
        random.Random("E103/teacher-choice/"+f).shuffle(shuffled)
        fold.update({t:i%4 for i,t in enumerate(shuffled)})
    spec=dict(code=digest(Path(__file__)),references=[digest(SOURCE/"result.json"),digest(PUPILS/"result.json")],
              train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),candidates=sorted(folders),fold=fold,
              design="Use eight frozen policies with complete authenticated greedy records on native train960 and held40. "
              "On four fixed folds of 24 parents per family choose the best teacher per family on the other 72. "
              "Compare its pre-existing outcomes on the 24 with those of the best single teacher selected on the same "
              "720 total parents. Ties use global fit wins then stable name. Repeat on held40 using the whole train960 "
              "only for selection; four held parents per family. Cross-fitting is for teacher selection only: actors "
              "may already have trained on all train960. This retrospective attribution is not a deployable policy or "
              "a development score. Consider family-conditional train-data collection only if cross-fitted improvement "
              "over globally selected teacher is >=10 native training maps, >=3 distinct specialists contribute, "
              ">=2 families improve, and held performance does not fall. No dev recordings or optimizer.")
    course.register(OUT/"registration.json",spec)
    results={s:{} for s in data}
    for s,rs in data.items():
        for k,root in folders.items():
            obs={}
            for i in range(0,len(rs),20):
                fn=f"{i:04d}.json"
                f=root/s/fn
                if k=="source37":
                    sha=former["for37"][s][fn]
                elif k in former["other_refs"][s]:
                    sha=former["other_refs"][s][k][fn]
                else:
                    sha=pupils["outcomes"][k]["files"][f"{k}/{s}/{fn}"]
                assert digest(f)==sha
                for row,v in zip(rs[i:i+20],read(f),strict=True):
                    assert row["name"]==v["name"] and row["task_id"] not in obs
                    obs[row["task_id"]]=int(v["success"])
            results[s][k]=obs
    assignments=[]
    counts=defaultdict(Counter)
    byfamily=defaultdict(lambda:defaultdict(Counter))
    for heldfold in (0,1,2,3,None):
        test="held" if heldfold is None else "train"
        fit=[r for r in data["train"] if heldfold is None or fold[r["task_id"]]!=heldfold]
        check=[r for r in data[test] if heldfold is None or fold[r["task_id"]]==heldfold]
        totals={k:sum(v[r["task_id"]] for r in fit) for k,v in results["train"].items()}
        global_best=min(totals,key=lambda k:(-totals[k],k))
        chosen={}
        details={}
        for family in families:
            local={k:sum(v[r["task_id"]] for r in fit if r["family"]==family) for k,v in results["train"].items()}
            best=min(local,key=lambda k:(-local[k],-totals[k],k))
            chosen[family]=best
            details[family]=local
        assignments.append(dict(fold=heldfold,global_teacher=global_best,teachers=chosen,fit=totals,fit_per_family=details))
        for r in check:
            f,t=r["family"],r["task_id"]
            a,b=(results[test][k][t] for k in (global_best,chosen[f]))
            for c in (counts[test],byfamily[test][f]):
                c.update(n=1,single=a,specialized=b,gained=b>a,lost=b<a)
    contributors={k for row in assignments[:-1] for k in row["teachers"].values()}
    gain=counts["train"]["specialized"]-counts["train"]["single"]
    eligible=(gain>=10 and len(contributors)>=3 and sum(v["gained"]>v["lost"] for v in byfamily["train"].values())>=2
              and counts["held"]["specialized"]>=counts["held"]["single"])
    assert counts["train"]["n"]==960 and counts["held"]["n"]==40
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),assignments=assignments,counts=counts,
                    byfamily=byfamily,contributors=sorted(contributors),eligible=eligible))
    print("Cross-fitted teacher assignment",dict(counts["train"]),dict(counts["held"]),sorted(contributors),eligible,flush=True)


if __name__=="__main__":
    main()
