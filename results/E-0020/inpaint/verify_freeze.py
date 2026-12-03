"""N01/N03 specimen, no trips. Verify D4 alignment and frozen parameter groups."""
import json
from pathlib import Path

import numpy as np
import torch

from runtime import HERE, bank
from geometry_fit import Scenes


def transformed(a,k,flip):
    rotated = np.rot90(a,k,axes=(-2,-1))
    return rotated[..., ::-1] if flip else rotated


def main():
    scenes = Scenes(bank("train")[:8])
    symmetries = set()
    for i in range(64):
        seed = 20471+i
        probe = np.random.default_rng(seed)
        raw = scenes.sample(i%8,probe,False)
        k,flip = int(probe.integers(4)), bool(probe.integers(2))
        transformed_sample = scenes.sample(i%8,np.random.default_rng(seed),True)
        for a,b in zip(raw,transformed_sample):
            assert np.array_equal(transformed(a,k,flip),b)
        symmetries.add((k,flip))
    assert len(symmetries)==8
    paths = ["N00/initial.pt","N01/geometry.pt","N03/frozen.pt"]
    states = [torch.load(HERE/"runs"/p,map_location="cpu",weights_only=True) for p in paths]
    def delta(a,b,prefix):
        return max(float((a[k]-b[k]).abs().max()) for k in a if k.startswith(prefix))
    changes = {f"{i}_{kind}":delta(states[i],states[i+1],kind)
               for i in range(2) for kind in ("roads","head")}
    assert changes["0_roads"]>0 and changes["0_head"]==0 and changes["1_roads"]==0 and changes["1_head"]>0
    obj = dict(train_samples=64,transforms=len(symmetries),max_abs=changes,states=paths)
    (HERE/"runs/N03/freeze-check.json").write_text(json.dumps(obj,indent=2),encoding="utf-8")
    print(obj)


if __name__ == "__main__":
    main()

