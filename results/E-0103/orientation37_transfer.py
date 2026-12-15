"""Проверить перенос подготовительного снимка 37/100 и скорость изменения его весов."""
import json
from itertools import islice
from pathlib import Path
from unittest.mock import patch
import torch
import measure
import night
from family_report import publish
from frontier_data import FOLDER
from own_grpo_transfer import BANK,RetrySchedule,WIDTH,fit_pooled,transfer
from paired_orientation_student import OUT as PREP
from protocol import DEV,HERE,SEED,course,digest,read

OUT=HERE/"orientation37-transfer"
PARENT=PREP/"models/warm/128"
ONLINE=(4096,16384,65536,131072)
CONTROL="orientation37-standard"
SLOW="orientation37-quarter"


def register():
    proof=read(PARENT/"dev-native-cpu-replay.json")
    assert proof["all_records_equal"] and proof["n"]==100 and proof["dev"]==37 and proof["commands"]==5373
    assert proof["weights"]==digest(PARENT/"weights.pt") and proof["bank"]==digest(DEV)
    def won(folder):
        return {r["name"] for r in read(folder/"dev/rides.json") if r["success"]}
    selected=won(PARENT)
    parents={"unrotated128":HERE/"paired-policy-student/hard/models/warm/128",
             "initial34":HERE/"runs/grpo-g4-own-achieved-more-s95002-achieved-elite-transfer/65536"}
    comparison={}
    for k,path in parents.items():
        old=won(path)
        comparison[k]=dict(before=len(old),after=len(selected),shared=len(old&selected),gained=len(selected-old),lost=len(old-selected))
    spec=dict(code=digest(Path(__file__)),weights=proof["weights"],replay=digest(PARENT/"dev-native-cpu-replay.json"),
              preparation=digest(PREP/"registration.json"),common=digest(HERE/"own_grpo_transfer.py"),seed=SEED,device="cuda",
              rates=[.000025,.00000625],budgets=ONLINE,comparison=comparison,
              design="Separate run from the preregistered held40 nomination. Take the 128-update preparation because it "
              "improved the allowed development metric from 34 to 37. Apply the established G4 x 16 real-rollout GRPO "
              "with fresh Adam at its ordinary or quarter rate. Keep 720 tasks, retry schedule, two epochs and four budgets. "
              "Check initial 16 tasks and every action before the first update across rates. For a setting that improves "
              "over its own 37 starting point, repeat both rates on seed+1 through the peak budget; stop on independently "
              "confirmed 50/100. Development has been used for selection. No score here establishes final-validation performance.")
    course.register(OUT/"registration.json",spec)
    return spec


def slow(budgets,seed):
    p=PARENT/"weights.pt"
    initial=measure.initialize
    def initialize(origin,s):
        assert origin==SLOW
        learner=initial("grpo",s)
        assert not learner.optim.state
        learner.net.load_state_dict(torch.load(p,map_location="cuda",weights_only=True)["state"])
        for g in learner.optim.param_groups: g["lr"]=.00000625
        return learner
    pools=read(HERE/"train-pools.json")
    pools.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for v in pools.values() for r in v}
    decision=BANK/"decisions/uniform-diagnostic.json"
    out=[]
    for b in budgets:
        cfg=dict(method="grpo",group=4,origin=SLOW,course="elite-transfer",seed=seed,budget=b,starts_per_batch=WIDTH,
                 learning_rate=.00000625,family_bank=digest(FOLDER/"train.json"),selection_file=decision.name,
                 selection_sha=digest(decision),source_weights=digest(p))
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
            r=night.run(cfg,pools,rows,RetrySchedule)
        assert read(HERE/"baselines"/f"{SLOW}-{seed}"/"dev/rides.json")==read(PARENT/"dev/rides.json")
        out.append(dict(budget=b,dev=r["dev"],stage=r["stage"],commands=r["commands"],updates=r["updates"],weights=r["weights"]))
        if r["dev"]>=50: night.verify_candidate(cfg,r)
        publish()
        if (HERE/"verified-target.json").exists(): break
    return out


def compare(seed,budgets):
    outputs={"standard":[],"quarter":[]}
    for b in budgets:
        outputs["standard"].extend(transfer(CONTROL,PARENT,[b],seed))
        if (HERE/"verified-target.json").exists(): return outputs
        outputs["quarter"].extend(slow([b],seed))
        if (HERE/"verified-target.json").exists(): return outputs
        if b==budgets[0]:
            runs=[]
            for label in (CONTROL,SLOW):
                with (HERE/"runs"/f"grpo-g4-{label}-s{seed}-elite-transfer"/"groups.jsonl").open(encoding="utf-8") as f:
                    runs.append([json.loads(l) for l in islice(f,WIDTH)])
            assert len(runs[0])==len(runs[1])==WIDTH
            for a,c in zip(*runs,strict=True):
                assert all(a[k]==c[k] for k in ("task","kind","rides","commands","wins","varying","accepted"))
            course.register(OUT/f"matched-first-batch-{seed}.json",dict(groups=WIDTH,rides=4*WIDTH,commands=runs[0][-1]["commands"],
                            standard=outputs["standard"][0]["weights"],quarter=outputs["quarter"][0]["weights"]))
    return outputs


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    register()
    assert torch.cuda.is_available()
    result=compare(SEED,ONLINE)
    if (HERE/"verified-target.json").exists(): return
    best=max(result["standard"]+result["quarter"],key=lambda p:(p["dev"],p["stage"],-p["budget"]))
    repeat=None
    if best["dev"]>37:
        repeat=compare(SEED+1,[b for b in ONLINE if b<=best["budget"]])
        if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=result,repeat=repeat))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]: register()
    else: main()
