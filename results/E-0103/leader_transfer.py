"""Парное продолжение GRPO и LLDS с независимо воспроизведённого лидера курса дистанций."""
from unittest.mock import patch

import torch

import measure
import night
from family_report import publish
from protocol import DEV, HERE, LONG, SEED, SHORT, course, digest, read

OUT=HERE/"leader-transfer"
PARENT=HERE/"runs/grpo-g4-grpo-s95002-family-fixed-r2/131072"
ORIGIN="distance24"


def nominate():
    replay=read(PARENT/"dev-native-cpu-replay.json")
    point=read(PARENT/"summary.json")
    assert replay["bank"]==digest(DEV) and replay["n"]==100 and replay["dev"]==point["dev"]==24
    assert replay["all_records_equal"] and replay["weights"]==point["weights"]==digest(PARENT/"weights.pt")
    result=dict(origin=ORIGIN,parent=PARENT.relative_to(HERE).as_posix(),weights=point["weights"],
         parent_commands=point["commands"],parent_origin="E-0102 GRPO",prior_cost="E-0102 scratch b12 plus 131081 commands",
         replay=digest(PARENT/"dev-native-cpu-replay.json"),selection="first independently replayed snapshot above 23",
         variants=["grpo","llds"],group=32,seed=SEED,comparison="same E-0102 mixed course, unchanged GRPO / LLDS loss",
         training=digest(HERE/"train-pools.json"),device="cuda",epochs=2,lr=.0001,T=.25,optimizer="fresh Adam",
         budgets=[SHORT,LONG],extension="run both short; if either retains at least 24, continue both to long and compare on seed+1 to the better budget of the best first-seed candidate",
         sources={n:digest(HERE/n) for n in ("leader_transfer.py","night.py","objectives.py","measure.py","protocol.py")})
    course.register(OUT/"registration.json",result)
    return result


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"retention-course/complete.json").exists()
    reg=nominate()
    bank=read(HERE/"train-pools.json")
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    assert all("train" in r["name"] for r in rows.values())
    original=measure.initialize
    def initialize(origin,seed):
        if origin!=ORIGIN:
            return original(origin,seed)
        learner=original("grpo",seed)
        assert not learner.optim.state and learner.commands==learner.updates==0
        learner.net.load_state_dict(torch.load(PARENT/"weights.pt",weights_only=True,map_location="cuda")["state"])
        return learner
    outcomes=[]
    def pair(seed,budget):
        for method in reg["variants"]:
            cfg=dict(method=method,group=32,origin=ORIGIN,seed=seed,course="leader-transfer",budget=budget,
                     parent_weights=reg["weights"])
            result=night.run(cfg,bank,rows)
            base=HERE/"baselines"/f"{ORIGIN}-{seed}"
            assert read(base/"dev/rides.json")==read(PARENT/"dev/rides.json")
            outcomes.append(dict(method=method,seed=seed,budget=budget,dev=result["dev"],stage=result["stage"],weights=result["weights"]))
            if result["dev"]>=50:
                night.verify_candidate(cfg,result)
                publish()
                return
            publish()
    with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize):
        pair(SEED,SHORT)
        if (HERE/"verified-target.json").exists():
            return
        if max(x["dev"] for x in outcomes)>=24:
            pair(SEED,LONG)
            if (HERE/"verified-target.json").exists():
                return
            best=max(outcomes,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
            pair(SEED+1,SHORT)
            if (HERE/"verified-target.json").exists():
                return
            if best["budget"]==LONG:
                pair(SEED+1,LONG)
    if not (HERE/"verified-target.json").exists():
        course.register(OUT/"complete.json",dict(outcomes=outcomes))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--nominate"]:
        print(nominate(),flush=True)
    else:
        main()
