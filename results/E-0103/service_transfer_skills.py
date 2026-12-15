"""Воспроизвести требующие объезда задачи до переноса и после при одинаковом выборе карт."""
from pathlib import Path
import sys
import torch

from early_family39 import LEADER
from frontier_data import FOLDER
from protocol import HERE, course, digest, read, SEED
from retry_candidates import rides
from service39_inspection import side, stats
from service_source_transfer import OUT as RUN
from service_specialists import LABELS, SERVICE, OUT as PRIOR
from train_policy_drift import network

OUT=HERE/"service-transfer-skills"


def definitions():
    reg=read(RUN/"registration.json")
    assert read(RUN/"screen.json")["nominee"]=="three"
    sources={k:HERE/v for k,v in reg["sources"].items()}
    sources["synthesis"]=RUN/"candidates/three"
    names={"top39":LEADER,**sources}
    for b in (16384,65536):
        for k in sources:
            names[f"{k}-{b}"]=HERE/"runs"/f"grpo-g4-selected-source-{k}-s{SEED}-elite-transfer"/str(b)
    prior=read(PRIOR/"registration.json")
    spec=dict(code=digest(Path(__file__)),study=digest(RUN/"registration.json"),actor=digest(PRIOR/"registration.json"),
              sources={k:v.relative_to(HERE).as_posix() for k,v in names.items()},service=digest(SERVICE/"probe.json"),
              classification=digest(LABELS/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
              evaluator=digest(HERE/"service39_inspection.py"),rides=digest(HERE/"retry_candidates.py"),
              design="62 original train and four held maps with no physically safe geometric shortest route. "
              "17 separate paired held goals. Compare each source before and after transfer at 16k and 65k, "
              "leader39 as context. Reuse 40 existing stage 4,5 tapes. No dev selection or update.")
    assert spec["classification"]==prior["difficulty"] and all(spec[k]==prior[k] for k in ("train","held","service"))
    course.register(OUT/"registration.json",spec)
    labels=read(LABELS/"result.json")["maps"]
    groups={}
    for k in ("train","held"):
        hard={n for n,item in labels[k].items() if item["classification"]=="no_safe_geodesic"}
        groups[k]=[row for row in read(FOLDER/("train.json" if k=="train" else "probe.json"))["native"] if row["name"] in hard]
        assert len(groups[k])==len(hard)
    groups.update(read(SERVICE/"probe.json"))
    assert {k:len(v)for k,v in groups.items()}==dict(train=62,held=4,safe=17,hard=17)
    stage=[x for x in course.bank("stage") if x["stage"] in (4,5)]
    return groups,names,stage


@torch.inference_mode()
def main(first):
    torch.set_num_threads(1)
    groups,names,stage=definitions()
    output={}
    won={}
    for name,p in names.items():
        if first and name.endswith("-65536"): continue
        if (HERE/"verified-target.json").exists():return
        weight=p/"weights.pt"
        assert digest(weight)==read(p/"summary.json")["weights"]
        actor=network(weight)
        files={}
        current={}
        for k,rows in groups.items():
            f=OUT/name/(k+".json")
            if not f.exists():
                results=[]
                for i in range(0,len(rows),20):
                    results.extend(rides(actor,rows[i:i+20],0.,SEED))
                course.register(f,results)
            files[k]=digest(f)
            records=read(f)
            assert [v["name"]for v in records]==[v["name"]for v in rows]
            a={i for i,v in enumerate(records) if v["success"]}
            before=won.get((name.split("-")[0],k),a)
            won[name,k]=a
            current[k]=dict(maps=len(rows),wins=len(a),gained=len(a-before),lost=len(before-a),
                            commands=sum(x["steps"] for x in records),visits=sum(bool(x["services"]) for x in records))
        old={x["name"]:x for x in read(p/"stage/rides.json")}
        assert len(old)==100
        for k,rows in (("4required",[x for x in stage if x["stage"]==4 and x["required"]]),
                       ("4optional",[x for x in stage if x["stage"]==4 and not x["required"]]),
                       ("5",[x for x in stage if x["stage"]==5])):
            recs=[old[x["name"]] for x in rows]
            current[k]=dict(**stats(rows,recs),**side(rows,recs))
        report=dict(weights=digest(weight),tapes=files,stage=digest(p/"stage/rides.json"),groups=current)
        course.register(OUT/name/"report.json",report)
        output[name]=report
        print(name,[current[k]["wins"]for k in ("train","held","safe","hard")],
              [(current[k]["success"],current[k].get("turned"))for k in ("4required","4optional","5")],flush=True)
    course.register(OUT/("initial.json" if first else "result.json"),dict(registration=digest(OUT/"registration.json"),results=output))


if __name__=="__main__":
    main(sys.argv[1:]==["--first"])
