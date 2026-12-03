"""D4 на полностью меченой искусственной записи; сверка базовых тензоров и старых логов."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
J = EXP / "vision"
sys.path.insert(0,str(J))
from fit import augment
from maze.interface import Move


def main():
    # Независимый оракул задан матрицами на экранных координатах x вправо, y вниз.
    transformations = np.array([[[1,0],[0,1]],[[0,1],[-1,0]],[[-1,0],[0,-1]],[[0,-1],[1,0]],
                                [[-1,0],[0,1]],[[0,-1],[-1,0]],[[1,0],[0,-1]],[[0,1],[1,0]]])
    dims = {"local":(25,25),"global_grid":(33,33),"scalars":(12,),"route":(8,3,15),
            "prior":(8,3),"action":(8,),"aux":(3,8),"serviced":(2,)}
    original = {key:np.arange(1,np.prod(shape)+1,dtype=float).reshape((1,*shape))
                for key, shape in dims.items()}
    moves = [m.value for m in Move]
    tests = []
    for sym, matrix in enumerate(transformations):
        actual = augment({k:v.copy() for k,v in original.items()},sym)
        expected = {k:v.copy() for k,v in original.items()}
        for key in ("local","global_grid"):
            size = dims[key][0]
            y,x = np.indices((size,size))
            tx,ty = (matrix @ (np.array([x,y]).reshape(2,-1)-size//2))+size//2
            expected[key][0,ty,tx] = original[key].ravel()
        for i,v in enumerate(moves):
            to = moves.index(tuple(matrix@v))
            for key in ("action","route","prior"):
                expected[key][:,to] = original[key][:,i]
            expected["aux"][:,:,to] = original["aux"][:,:,i]
        for start in (0,6):
            expected["scalars"][0,start:start+2] = matrix@original["scalars"][0,start:start+2]
        if matrix[0,0]==0:
            expected["scalars"][:,10:] = original["scalars"][:,[11,10]]
        for key in dims:
            np.testing.assert_array_equal(actual[key],expected[key])
        tests.append({"symmetry":sym,"action_axes":8,"matching_fields":list(dims)})
    run = J/"runs"
    base = EXP/"itinerary/runs/I02/frozen.pt"
    reference = torch.load(base,weights_only=True,map_location="cpu")
    copies = {}
    for phase in ("J00","J01s","J02"):
        for p in sorted((run/phase).glob("*.pt")):
            state = torch.load(p,weights_only=True,map_location="cpu")
            keys = {k[5:] for k in state if k.startswith("base.")}
            assert keys == set(reference)
            for k in keys:
                assert torch.equal(state["base."+k],reference[k])
            copies[f"{phase}/{p.name}"] = len(keys)
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(J/"route_base.py")==digest(EXP/"itinerary/policy_impl.py")
    def sequences(p):
        return {r["name"]:(r["status"],r["moves"]) for r in map(json.loads,p.read_bytes().splitlines())}
    old = sequences(EXP/"evaluation/audit-dev/I04b/outcomes.jsonl")
    assert len(old)==100 and old==sequences(run/"J00/dev.jsonl")
    return {"D4":tests,"copied_source_sha256":digest(J/"route_base.py"),"I02_sha256":digest(base),
            "unchanged_base_tensors_by_checkpoint":copies,"J00_identical_I04b":100,"extra_episodes":0}


if __name__ == "__main__":
    print(json.dumps(main(),indent=2))
