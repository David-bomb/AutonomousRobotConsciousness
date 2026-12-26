"""Посещение сервисов на учебном курсе и проверка уже записанных этапных лент."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import torch

from early_family39 import LEADER,PARENT
from protocol import SEED,HERE,course,digest,read
from retry_candidates import rides
from train_policy_drift import network

OUT=HERE/"service39-inspection"
ACTORS={"prep38":PARENT,"initial39":LEADER,
        "route39":HERE/"runs/grpo-g4-route39-gap-close-128-s95002-elite-transfer/1024",
        "extended":HERE/"runs/grpo-g4-prior38-continued-8192-s95002-elite-transfer/131072",
        "bridge":HERE/"runs/grpo-g16-grpo-s95002-service-bridge/262144"}


def stats(rows,tapes):
    counts=Counter()
    for row,tape in zip(rows,tapes,strict=True):
        assert row["name"]==tape["name"]
        required=row["required"]
        visits=tape["services"]
        counts.update(maps=1,success=tape["success"],qualified=tape["qualified"],any_visit=bool(visits),
                      first=bool(required) and visits.startswith(required[0]),required=bool(required) and visits.startswith(required),
                      steps=tape["steps"],bumps=tape["bumps"])
    return dict(counts)


def side(rows,tapes):
    # Read geometry only AFTER the action tapes are complete.
    c=Counter()
    for row,tape in zip(rows,tapes,strict=True):
        if not row["required"]: continue
        x,y=course.locate(row["grid"],"A")
        gx,gy=course.locate(row["grid"],"B")
        bx,by=course.locate(row["grid"],row["required"][0])
        assert (gx==x)!=(gy==y)
        cross=(bx if gx!=x else x,by if gy!=y else y)
        assert cross!=(bx,by)
        turn=(cross[0]+int(bx>cross[0])-int(bx<cross[0]),cross[1]+int(by>cross[1])-int(by<cross[1]))
        drive=course.CourseRide(row)
        found=False
        for t,cmd in enumerate(tape["commands"]):
            before=drive.env.position
            stop=drive.step(int(cmd))[1]
            assert stop==(t+1==tape["steps"])
            if before==cross and not found:
                found=True
                local=drive.env.position==turn
                c.update(at_junction=1,turned=local,finished_after_turn=local and tape["success"])
        assert drive.record()==tape
        c.update(total=1)
    return dict(c)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    pools=read(HERE/"train-pools.json")
    bridge=read(HERE/"service-bridge/train.json")
    spec=dict(code=digest(Path(__file__)),pools=digest(HERE/"train-pools.json"),
              bridge=digest(HERE/"service-bridge/train.json"),runner=digest(HERE/"retry_candidates.py"),
              actors={a:dict(folder=p.relative_to(HERE).as_posix(),weights=digest(p/"weights.pt"),
                             stage=digest(p/"stage/rides.json")) for a,p in ACTORS.items()},
              design="One frozen greedy trip per train start from the released s4,s5 and bridge sets. Record "
              "terminal finish, visitation, first required service and first branch access, with junction "
              "classification only after the recorded trip. Reuse 40 existing s4 and s5 tapes per actor. "
              "Report actual grouped return exposure in the two long online controls on the historical "
              "s4 and s5 training starts. No stage data in training or selection; no action override.")
    course.register(OUT/"registration.json",spec)
    stage=[x for x in course.bank("stage") if x["stage"] in (4,5)]
    sources={**bridge,"s4-required":[x for x in pools["4"] if x["required"]],
             "s4-optional":[x for x in pools["4"] if not x["required"]],"s5":pools["5"]}
    summaries={}
    for name,parent in ACTORS.items():
        actor=network(parent/"weights.pt")
        val={x["name"]:x for x in read(parent/"stage/rides.json")}
        results={}
        for cohort,rows in sources.items():
            if (HERE/"verified-target.json").exists():return
            assert all("train" in x["name"] for x in rows)
            path=OUT/name/(cohort+".json")
            if not path.exists():
                tapes=[]
                for i in range(0,len(rows),48):
                    tapes.extend(rides(actor,rows[i:i+48],0.,SEED))
                course.register(path,tapes)
            tapes=read(path)
            a=stats(rows,tapes)
            if cohort!="inline":a.update(side(rows,tapes))
            results[cohort]=dict(sha=digest(path),**a)
        for k,selected in (("4-required",[x for x in stage if x["stage"]==4 and x["required"]]),
                           ("4-optional",[x for x in stage if x["stage"]==4 and not x["required"]]),
                           ("5",[x for x in stage if x["stage"]==5])):
            tapes=[val[x["name"]] for x in selected]
            results["stage-"+k]=dict(**stats(selected,tapes),**side(selected,tapes))
        summaries[name]=results
        course.register(OUT/name/"report.json",results)
        print(name,[(k,v["maps"],v["success"],v.get("turned"),v["first"])for k,v in results.items()],flush=True)
    byid={x["task_id"]:x for z in ("4","5") for x in pools[z]}
    exposure={}
    for n in ("retention39-g1-direct","prior38-continued-8192"):
        p=HERE/"runs"/f"grpo-g4-{n}-s95002-elite-transfer"
        stop=read(p/"131072/summary.json")["groups"]
        c=defaultdict(Counter)
        with (p/"groups.jsonl").open(encoding="utf-8") as f:
            for i in range(stop):
                g=json.loads(next(f))
                row=byid.get(g["task"])
                if row is None:continue
                kind=str(row["stage"])+("-required" if row["required"] else "-optional")
                c[kind].update(groups=1,rides=len(g["rides"]),finishes=g["wins"],different=g["varying"],
                               visits=sum(bool(z["services"]) for z in g["rides"]))
        exposure[n]=dict(c)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),actors=summaries,exposure=exposure))
    print("Exposure",exposure,flush=True)


if __name__=="__main__":main()
