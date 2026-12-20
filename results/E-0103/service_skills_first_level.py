"""После пилота фазы 64. Оценка первого уровня и запаса хода только по замороженным решениям."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import torch

from protocol import SEED, course, digest, read
from retry_candidates import rides
from service_pair_deadlines import oracle, classify
from train_policy_drift import network
from service_skills_maps import OUT, ROOT

DEST=OUT/"pilot-audit"


def counts(rows,tapes,seen):
    result=defaultdict(Counter)
    for x,t in zip(rows,tapes,strict=True):
        assert x["name"]==t["name"] and x["feasible_length"]==t["shortest"]
        mode="mandatory" if x["required"] else "optional"
        label="seen" if x["task_id"] in seen else "rest"
        for k in ("all",mode,label+"-"+mode,x["family"]):
            result[k].update(n=1,qualified=int(t["success"] and t["services"]==x["required"]),
                             finished=t["success"],service=int(bool(t["services"])),steps=t["steps"])
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    assert digest(OUT/"registration.json")==read(OUT/"admission.json")["registration"]
    for path in ("train-pools.json","validation.json"):
        assert digest(OUT/path)==read(OUT/"registration.json")["files"]["service-skills-v1/"+path]
    train=[x for k,group in read(OUT/"train-pools.json").items() if k!="native" for x in group if x["band"]==1]
    held=[x for group in read(OUT/"validation.json").values() for x in group]
    assert len(train)==250 and len(held)==200
    checks={x["name"]:oracle(x) for x in held if x["required"]}
    assert len(checks)==160
    DEST.mkdir(exist_ok=True)
    spec=dict(code=digest(Path(__file__)),pilot=digest(OUT/"comparison-00.json"),selection=False,
              oracle=digest(ROOT/"service_pair_deadlines.py"),device="cpu",greedy=True,seed=SEED)
    course.register(DEST/"registration.json",spec)
    summary={}
    for point in read(OUT/"comparison-00.json")["points"]:
        cfg=point["config"]
        if cfg["budget"]!=65536: continue
        arm=cfg["arm"]
        folder=ROOT/point["folder"]
        assert digest(folder/"weights.pt")==point["weights"]
        seen=set()
        with (folder.parent/"groups.jsonl").open(encoding="utf-8") as file:
            for _ in range(point["groups"]): seen.add(json.loads(next(file))["task"])
        path=DEST/(arm+"-train.json")
        if not path.exists():
            net=network(folder/"weights.pt")
            records=[]
            for i in range(0,len(train),25):
                records.extend(rides(net,train[i:i+25],0.,SEED))
            course.register(path,dict(weights=point["weights"],records=records))
        assert read(path)["weights"]==point["weights"]
        familiar=counts(train,read(path)["records"],seen)
        frozen=read(folder/"skills-200.json")
        assert frozen["weights"]==point["weights"] and frozen["bank"]==digest(OUT/"validation.json")
        tapes={t["name"]:t for t in frozen["tapes"]}
        first=[x for x in held if x["band"]==1]
        grade=counts(first,[tapes[x["name"]] for x in first],seen)
        assert grade["all"]["qualified"]==sum(z["qualified"] for z in point["service"]["1"].values())
        details=[]
        causes=defaultdict(Counter)
        for x in held:
            if x["required"]:
                t=tapes[x["name"]]
                z=classify(x,t,checks[x["name"]])
                z.update(required=x["required"],services=t["services"],band=x["band"],family=x["family"])
                details.append(z)
                for k in ("all",x["family"],"band-"+str(x["band"])):
                    causes[k].update([z["category"]])
                    causes[k].update(n=1,first_action=int(z.get("lost_at")==1),first_three=int(z.get("lost_at",4)<=3),
                                     toward_goal=int(z.get("kind")=="closer"),blocked=int(z.get("kind")=="blocked"),
                                     qualified=int(t["success"] and t["services"]==x["required"]))
        assert len(details)==160
        traces=DEST/(arm+"-deadlines.json")
        course.register(traces,dict(weights=point["weights"],items=details))
        summary[arm]=dict(train=familiar,validation=grade,mandatory=causes,
                          source=point["folder"],tape=digest(path),losses=digest(traces))
        print(arm,dict(familiar["all"]),dict(grade["all"]),dict(causes["all"]),flush=True)
    assert set(summary)=={"original","balanced","progressive"}
    course.register(DEST/"report.json",dict(registration=digest(DEST/"registration.json"),points=summary))


if __name__=="__main__":
    main()
