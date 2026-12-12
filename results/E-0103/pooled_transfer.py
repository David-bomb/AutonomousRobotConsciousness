"""После пика 25/100 сравнить два шага Adam при продолжении того же смешанного GRPO."""
from unittest.mock import patch
import torch

import measure
import night
from family_report import publish
from frontier_data import FOLDER
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, course, digest, read
from retry_candidates import OUT as BANK
from retry_course import RetrySchedule, assess_training

OUT=HERE/"pooled-transfer"
PARENT=HERE/"runs/grpo-g4-grpo-s95002-retry-16-groups/131072"
ORIGIN="pooled25"
RATES={"pooled-lr100":1e-4,"pooled-lr025":2.5e-5}
BUDGETS=(32768,65536,131072,262144)


def register():
    proof=read(PARENT/"dev-native-cpu-replay.json")
    assert proof["dev"]==25 and proof["n"]==100 and proof["weights"]==digest(PARENT/"weights.pt")
    reg=dict(seed=SEED,origin=ORIGIN,parent=str(PARENT.relative_to(HERE)),parent_weights=proof["weights"],replay=digest(PARENT/"dev-native-cpu-replay.json"),
             reason="Matched gradient by 16 starts reached 25 on dev at 131181 actions and fell to 18 at the next freeze.",
             rates=RATES,budgets=BUDGETS,group=4,starts=WIDTH,T=.25,epochs=2,adam="fresh in both arms",device="cuda",
             rule="Run both rates to four budgets. If either exceeds parent 25, repeat both to best budget on seed+1.",
             source=digest(FOLDER/"train.json"),tasks=digest(BANK/"candidates.json"),
             code={f:digest(HERE/f) for f in ("pooled_transfer.py","pooled_groups.py","night.py","objectives.py","retry_course.py")})
    course.register(OUT/"registration.json",reg)
    return reg


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"return-pretraining/complete.json").exists()
    reg=register()
    pools=read(HERE/"train-pools.json")
    pools.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in pools.values() for r in pool}
    tasks={tid:rows[tid] for tid in read(BANK/"candidates.json")["labels"]}
    assert len(tasks)==720 and all("train" in r["name"] for r in rows.values())
    decision=BANK/"decisions/uniform-diagnostic.json"
    original=measure.initialize
    scores=[]
    def pair(seed,budget):
        for variant,rate in RATES.items():
            def initialize(origin,seed):
                if origin!=ORIGIN:
                    return original(origin,seed)
                learner=original("grpo",seed)
                assert not learner.optim.state
                learner.net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
                for hyper in learner.optim.param_groups:
                    hyper["lr"]=rate
                return learner
            cfg=dict(method="grpo",group=4,seed=seed,origin=ORIGIN,course=variant,budget=budget,learning_rate=rate,
                starts_per_batch=WIDTH,family_bank=reg["source"],selection_file=decision.name,selection_sha=digest(decision),source_weights=reg["parent_weights"])
            with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
                point=night.run(cfg,pools,rows,RetrySchedule)
                assert read(HERE/"baselines"/f"{ORIGIN}-{seed}"/"dev/rides.json")==read(PARENT/"dev/rides.json")
                if point["dev"]>=50:
                    night.verify_candidate(cfg,point)
                    publish()
                    return
            folder=HERE/"runs"/night.key(cfg)/str(budget)
            failed=assess_training(folder,cfg,tasks)
            assert point["updates"]==2*point["groups"]
            scores.append(dict(seed=seed,budget=budget,rate=rate,dev=point["dev"],stage=point["stage"],wins720=len(tasks)-len(failed),
                               commands=point["commands"],weights=point["weights"]))
            publish()
    for b in BUDGETS:
        pair(SEED,b)
        if (HERE/"verified-target.json").exists():
            return
    winner=max(scores,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    if winner["dev"]>25:
        for b in BUDGETS:
            pair(SEED+1,b)
            if (HERE/"verified-target.json").exists():
                return
            if b==winner["budget"]:
                break
    course.register(OUT/"complete.json",dict(outcomes=scores))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        main()
