"""Перенос GRPO и LLDS из одного среднего набора весов по тому же протоколу, что и у родителя."""
from unittest.mock import patch

import leader_transfer as driver
from mean_initialization import OUT as MEAN
from protocol import HERE, LONG, SEED, SHORT, course, digest, read

OUT=HERE/"mean-transfer"
ORIGIN="mean22"


def nomination():
    training=read(MEAN/"train-result.json")
    point=read(MEAN/"summary.json")
    proof=read(MEAN/"dev-native-cpu-replay.json")
    assert training["gate"] and point["dev"]==proof["dev"]==22 and proof["n"]==100
    assert point["weights"]==training["weights"]==proof["weights"]==digest(MEAN/"weights.pt")
    result=dict(origin=ORIGIN,weights=point["weights"],parents=point["parents"],pretrain=training["totals"],
                start_dev=point["dev"],start_stage=point["stage"],variants=["grpo","llds"],group=32,
                seed=SEED,T=.25,epochs=2,lr=.0001,device="cuda",optimizer="fresh Adam",
                matched="same E-0102 mixed course and budget as distance24 transfer; only starting weights differ",
                budgets=[SHORT,LONG],extension="run both short, if either reaches 24 continue both long and use the registered leader-transfer second-seed rule",
                dependencies={f:digest(HERE/f) for f in ("leader_transfer.py","mean_transfer.py","night.py","objectives.py","measure.py")},
                training=digest(HERE/"train-pools.json"),source=digest(MEAN/"registration.json"),replay=digest(MEAN/"dev-native-cpu-replay.json"))
    course.register(OUT/"registration.json",result)
    return result


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"linked-course/complete.json").exists() and (HERE/"leader-transfer/complete.json").exists()
    reg=nomination()
    with patch.object(driver,"PARENT",MEAN),patch.object(driver,"ORIGIN",ORIGIN),patch.object(driver,"OUT",OUT),patch.object(driver,"nominate",return_value=reg):
        driver.main()


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--nominate"]:
        print(nomination(),flush=True)
    else:
        main()
