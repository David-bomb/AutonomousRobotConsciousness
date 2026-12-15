"""Повышение температуры только после наблюдаемой неудачной попытки хода."""
from collections import Counter
import hashlib
import torch
from escape_rollouts import trial
from protocol import DONORS, HERE, course, digest, read
from policy_impl import Navigator


def after_bump(net, normal=.25, blocked=.5):
    if min(normal,blocked)<=0:
        raise ValueError("Both temperatures must be positive")
    def rescale(module,inputs,scores):
        local=inputs[2]
        # index 80 is the native 'last command did not move' flag in the existing encoder.
        blocked_flag=local[:,80:81]
        scale=(.25/normal)+blocked_flag*((.25/blocked)-(.25/normal))
        return scores*scale
    return net.register_forward_hook(rescale)


def main():
    torch.set_num_threads(1)
    net=Navigator()
    net.load_state_dict(torch.load(DONORS["grpo"],map_location="cpu",weights_only=True)["state"])
    net.eval()
    handle=after_bump(net)
    cases=read(HERE/"train-escape-probabilities.json")["cases"]
    total=Counter()
    for case in cases:
        folder=HERE/case["source"]
        row=next(r for r in read(folder/"train.json")[case["band"]] if r["name"]==case["name"])
        original=next(r for r in read(folder/"probe"/case["band"]/"rides.json") if r["name"]==case["name"])
        prefix=original["commands"][:case["index"]]
        target=HERE/"escape-rollouts"/case["band"]/case["name"]
        seed=int.from_bytes(hashlib.sha256(f"E103-escape/{case['band']}/{case['name']}".encode()).digest()[:4],"little")
        result=trial(net,row,prefix,.25,seed)
        uniform=read(target/"0.5.json")
        assert [r["commands"][len(prefix)] for r in result["rides"]]==[r["commands"][len(prefix)] for r in uniform["rides"]]
        course.register(target/"after-bump.json",dict(weights=digest(DONORS["grpo"]),temperature=[.25,.5],
                                                     prefix=prefix,**result))
        total.update({k:result[k] for k in ("n","first_move","ever_moved","wins")})
    handle.remove()
    course.register(HERE/"escape-rollouts/after-bump.json",dict(total=total,cases=len(cases),
                    same_initial_draws_as_uniform_050=True,weights=digest(DONORS["grpo"])))
    print(total,flush=True)

if __name__=="__main__":
    main()
