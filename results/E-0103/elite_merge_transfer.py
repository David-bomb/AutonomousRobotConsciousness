"""Перенос одного заранее выбранного синтеза онлайн-снимков в GRPO и LLDS."""
from pathlib import Path
from unittest.mock import patch

from elite_weight_merge import OUT
import leader_transfer
from protocol import HERE, SEED, course, digest, read


def register():
    spec=dict(driver=digest(Path(__file__)),selection=digest(OUT/"registration.json"),transfer=digest(HERE/"leader_transfer.py"),
              methods=["grpo","llds"],origin="elite-shared",group=32,device="cuda",seed=SEED,first=65536,long=262144,
              design="After training-only nomination of a single model, start GRPO and LLDS from identical synthesized weights with fresh Adam. Reuse the registered pairwise transfer procedure and original mixed course. Extend both when at least one short result is >=24 and repeat the pair on the next seed through the winner's budget. Without an eligible synthesis, close the branch after preserving the two train panels.")
    course.register(OUT/"transfer-registration.json",spec)
    return spec


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    spec=register()
    result=read(OUT/"screen.json")
    winner=result["winner"]
    if winner is None:
        course.register(OUT/"complete.json",dict(screen=digest(OUT/"screen.json"),reason="No parameter combination passed both native train panels"))
        return
    folder=OUT/"candidates"/winner
    weights=read(folder/"summary.json")["weights"]
    assert weights==result["weights"]==digest(folder/"weights.pt")
    assert read(folder/"dev-native-cpu-replay.json")["weights"]==weights
    nomination=dict(origin=spec["origin"],parent=folder.relative_to(HERE).as_posix(),weights=weights,
                    variants=spec["methods"],group=spec["group"],dev=result["dev"],source=digest(OUT/"screen.json"),
                    registration=digest(OUT/"transfer-registration.json"))
    course.register(OUT/"nomination.json",nomination)
    with patch.object(leader_transfer,"ORIGIN",spec["origin"]),patch.object(leader_transfer,"OUT",OUT/"transfer"),patch.object(leader_transfer,"PARENT",folder),patch.object(leader_transfer,"nominate",return_value=nomination):
        leader_transfer.main()
    if not (HERE/"verified-target.json").exists():
        course.register(OUT/"complete.json",dict(screen=digest(OUT/"screen.json"),online=digest(OUT/"transfer/complete.json")))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        main()
