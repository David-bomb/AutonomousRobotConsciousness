"""Отделить исходы прямо размеченных учебных геометрий от остальных при второй передаче решений."""
from collections import Counter,defaultdict
from pathlib import Path
import torch
from frontier_data import FOLDER
from orientation37_sources import OUT as FORMER
from orientation37_transfer import PARENT
from protocol import HERE,SEED,course,digest,read
from retry_candidates import rides
from second_policy_decisions import OUT as DATA
from second_policy_student import OUT as STUDY
from teacher_decision_occupancy import OUT as LOCAL
from train_policy_drift import network

OUT=HERE/"second-policy-attribution"


def main():
    torch.set_num_threads(1)
    roots={k:STUDY/k/"models/warm/2048" for k in ("native","retain","oriented")}
    roots["online-oriented"]=HERE/"runs/grpo-g4-two-generation-oriented-2048-s95002-elite-transfer/65536"
    spec=dict(driver=digest(Path(__file__)),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
              occupancy=digest(LOCAL/"result.json"),targets=digest(DATA/"data.json"),source=digest(PARENT/"weights.pt"),
              weights={k:digest(f/"weights.pt") for k,f in roots.items()},
              design="After the observed improvement from 6 to 62 on 85 explicitly corrected training parents, evaluate "
              "ALL native960 and disjoint held40 from original A, once per frozen model. Compare the three equal-budget "
              "second-generation preparatory students and the strongest native dev online continuation of the oriented "
              "arm against the same source37. Split training by direct disagreement labels, the 85 parents carrying a "
              "verified one-command rescue, and the original 428 whose own winning actions were directly replayed. "
              "All 960 may have supplied anchors/earlier training, so these training strata are not held-out metrics. "
              "Reuse full free rides already verified for the 85 selected parents. Keep the existing dev values separate.")
    course.register(OUT/"registration.json",spec)
    meta=read(LOCAL/"result.json")
    causal=set(meta["files"])
    direct={t for t in read(HERE/"elite-initialization/data-registration.json")["parents"]}
    disagreement=set()
    for m in read(DATA/"data.json")["shards"]:
        f=DATA/"shards"/(m["task"]+".json")
        assert digest(f)==m["receipt"]
        if any(q["kind"]=="decision" for q in read(f)["tags"]): disagreement.add(m["task"])
    assert len(causal)==85 and causal<=disagreement
    before=read(FORMER/"result.json")["for37"]
    reuse={}
    for t,sha in meta["files"].items():
        f=LOCAL/"cases"/(t+".json")
        assert digest(f)==sha
        reuse[t]={k:v["free"] for k,v in read(f)["actors"].items()}
    outcomes={}
    evaluated={}
    for k,root in roots.items():
        net=network(root/"weights.pt")
        allstats=defaultdict(Counter)
        files={}
        for split,rows in (("train",read(FOLDER/"train.json")["native"]),("held",read(FOLDER/"probe.json")["native"])):
            for i in range(0,len(rows),20):
                if (HERE/"verified-target.json").exists(): return
                sub=rows[i:i+20]
                name=f"{i:04d}.json"
                old=FORMER/split/name
                assert digest(old)==before[split][name]
                a=read(old)
                path=OUT/k/split/name
                if not path.exists():
                    missing=[r for r in sub if r["task_id"] not in reuse]
                    fresh=rides(net,missing,0.,SEED) if missing else []
                    indexed={r["task_id"]:v for r,v in zip(missing,fresh,strict=True)}
                    observed=[reuse[r["task_id"]][k] if r["task_id"] in reuse else indexed[r["task_id"]] for r in sub]
                    course.register(path,observed)
                b=read(path)
                files[path.relative_to(OUT).as_posix()]=digest(path)
                for r,x,y in zip(sub,a,b,strict=True):
                    assert r["name"]==x["name"]==y["name"]
                    t=r["task_id"]
                    tags=[split]
                    if split=="train":
                        tags.extend(("causal" if t in causal else "no-causal","decisions" if t in disagreement else "no-decisions",
                                     "direct-actions" if t in direct else "no-direct-actions","family-"+r["family"]))
                    wx,wy=x["success"],y["success"]
                    for tag in tags: allstats[tag].update(n=1,before=wx,after=wy,both=wx and wy,gained=wy and not wx,lost=wx and not wy)
        assert allstats["causal"]["after"]==meta["free"][k]["free_wins"] and allstats["train"]["before"]==313 and allstats["held"]["before"]==11
        outcomes[k]=dict(stats=allstats,files=files)
        evaluated[k]=dict(dev=read(root/"summary.json")["dev"],held40=allstats["held"]["after"],train960=allstats["train"]["after"])
        print("Full native outcomes of second student",k,evaluated[k],dict(allstats["no-decisions"]),flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),outcomes=outcomes,evaluated=evaluated))


if __name__=="__main__": main()
