"""Проверить действия, поворот вероятностей и градиент обеих целей ученика."""
from pathlib import Path
import random

import numpy as np
import torch

from consensus_data import ACTOR, MAPS, OUT, SOURCE, transformed
from consensus_student import cross_entropy, draw, load, register
from frontier_data import FOLDER
from policy_impl import Navigator, batch, encode
from protocol import SEED, course, digest, read


def main():
    torch.set_num_threads(1)
    spec=register()
    pupils=read(OUT/"data.json")
    arrays,targets,tables=load()
    n=tables["size"]
    rng=np.random.default_rng(SEED)
    for _ in range(250):
        i=draw(rng,tables,None)
        assert len(i)==96 and (i[:48]<n).all() and (i[48:]>=n).all()
        labels=arrays["action"][i]
        assert (labels[:48]<8).all() and (labels[48:]>=8).all()
        assert (arrays["reward"][i[:48]]>=.849999).all() and (arrays["reward"][i[48:]]==1).all()
    rng_t=torch.Generator().manual_seed(SEED)
    for target in targets.values():
        scores=torch.randn(96,8,dtype=torch.float64,generator=rng_t,requires_grad=True)
        reference=target[labels].double()
        w=torch.from_numpy(arrays["reward"][i]).double()
        deriv,=torch.autograd.grad(cross_entropy(scores,reference,w),scores)
        exact=w[:,None]/(96*.25)*((scores.detach()/.25).softmax(1)*reference.sum(1,keepdim=True)-reference)
        torch.testing.assert_close(deriv,exact,rtol=1e-10,atol=1e-12)
    net=Navigator().eval()
    net.load_state_dict(torch.load(ACTOR/"weights.pt",map_location="cpu",weights_only=True)["state"])
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    rng_py=random.Random("E103-consensus-tensor-check")
    offsets=np.asarray(tables["teacher"][1])
    tested=0
    with torch.inference_mode():
        for parent in rng_py.sample(range(len(pupils["shards"])),80):
            entry=pupils["shards"][parent]
            tid=entry["task"]
            tape=read(SOURCE/"calibration"/(tid+".json"))["greedy"]["commands"]
            env=course.CourseRide(tasks[tid])
            seek=rng_py.randrange(entry["states"])
            seen=set()
            step=None
            for j,a in enumerate(tape):
                view=env.view()
                if view not in seen:
                    if len(seen)==seek:
                        step=j
                        break
                    seen.add(view)
                env.step(int(a))
            assert step is not None
            idx=np.array([n+offsets[parent]+seek])
            cells,geo,local=encode(env.view())
            canvas=arrays["grids"][idx][0]
            h,w=cells.shape
            assert np.array_equal(cells,canvas[:h,:w]) and not canvas[h:].any() and not canvas[:h,w:].any()
            assert np.array_equal(geo,arrays["geometry"][idx][0]) and np.array_equal(local,arrays["local"][idx][0])
            native_probs=[]
            for ori,perm in enumerate(MAPS):
                mirror,turns=divmod(ori,4)
                rotated=course.CourseRide(transformed(tasks[tid],turns,bool(mirror)))
                for a in tape[:step]:
                    if rotated.step(perm[int(a)])[1]:
                        raise ValueError("Unexpected terminal state in rotated prefix")
                logits=net(*batch([encode(rotated.view())],"cpu"))[0]
                native_probs.append((logits/.25).softmax(0)[perm])
            label=arrays["action"][idx][0]
            torch.testing.assert_close(native_probs[0],targets["single"][label],rtol=1e-4,atol=2e-6)
            torch.testing.assert_close(torch.stack(native_probs).mean(0),targets["consensus"][label],rtol=1e-4,atol=2e-6)
            tested+=1
    result=dict(driver=spec["driver"],check=digest(Path(__file__)),data=digest(OUT/"data.json"),
                native_states=tested,physical_orientations=tested*8,matched_half_batches=250,gradient="analytic on both targets")
    course.register(OUT/"check-v2.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
