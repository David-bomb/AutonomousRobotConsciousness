"""Жадная оценка единственного усреднённого Navigator после зарегистрированной учебной проверки."""
from pathlib import Path
import torch

from mean_initialization import OUT
from measure import measure
from policy_impl import Navigator
from protocol import DEV, HERE, course, digest, read
from replay_leader import replay


def main():
    if (HERE/"verified-target.json").exists():
        return
    pre=read(OUT/"train-result.json")
    assert pre["gate"] and pre["weights"]==digest(OUT/"weights.pt")
    registration=read(OUT/"registration.json")
    assert pre["registration"]==digest(OUT/"registration.json") and registration["alpha"]==[.5,.5]
    learner=Navigator().cuda().eval()
    learner.load_state_dict(torch.load(OUT/"weights.pt",weights_only=True,map_location="cuda")["state"])
    with torch.inference_mode():
        point=measure(learner,OUT/"weights.pt",OUT)
    point.update(config=dict(origin="mean-of-two-grpo",budget=0,seed=95002),commands=0,updates=0,
                 training_gate=pre["registration"],parents=registration["weights"],verifier=digest(Path(__file__)))
    course.register(OUT/"summary.json",point)
    torch.set_num_threads(1)
    with torch.inference_mode():
        proof=replay(OUT)
    assert proof["dev"]==point["dev"] and proof["bank"]==digest(DEV)
    if point["dev"]>=50:
        course.register(HERE/"verified-target.json",dict(**proof,source=OUT.relative_to(HERE).as_posix(),config=point["config"]))
    print("frozen initialization",point["dev"],point["stage"],"replay",proof["commands"],flush=True)


if __name__=="__main__":
    main()
