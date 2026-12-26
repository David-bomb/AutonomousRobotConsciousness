"""Reconstruct the optimizer clocks and minibatch RNG from the retained sample counts."""
import json
import math
import sys

import numpy as np
import torch

from check_training import HERE, RUNS, digest, order, read


def audit(last):
    schedule=order(last*32+1)
    rng=np.random.default_rng(3903)
    clock=0
    witnesses=[]
    for update in range(1,last+1):
        stage="P01p" if update==1 else ("P01s" if update<=8 else "P03")
        d=RUNS/stage/f"u-{update:04}"
        m=read(d/"metrics.json")
        retained=m["n"]
        for _ in range(4):
            rng.permutation(retained)
        clock+=4*math.ceil(retained/256)
        if update not in {1,8,64,192,384,last}:
            continue
        path=d/"resume.pt"
        assert digest(path)==m["resume_sha256"]
        s=torch.load(path,weights_only=True,map_location="cpu")
        assert s["update"]==update and s["next_name"]==schedule[update*32]
        assert s["rng"]==rng.bit_generator.state
        groups=s["adam"]["param_groups"]
        assert [(g["lr"],len(g["params"])) for g in groups]==[(.0001,15),(.0007,6)]
        state=s["adam"]["state"]
        assert {k for g in groups for k in g["params"]}==set(state)
        assert all(int(v["step"])==clock and torch.isfinite(v["exp_avg"]).all() and
                   torch.isfinite(v["exp_avg_sq"]).all() for v in state.values())
        witnesses.append(dict(update=update,adam_steps=clock,adam_tensors=len(state),
                              next_map_and_rng_match=True,resume_sha256=digest(path)))
    output=dict(through_update=last,checkpoints=witnesses)
    with (HERE/f"resume-through-{last:04}.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(output,f,indent=2)
        f.write("\n")
    print(output)


if __name__=="__main__":
    audit(int(sys.argv[1]))
