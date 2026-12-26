import hashlib
import json
from pathlib import Path
import sys
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from native85 import build
from addressed85 import Sequence

def compare(left,right):
    a=left.state_dict();b=right.state_dict()
    assert a.keys()==b.keys()
    diffs={k:float((v-b[k]).abs().max()) for k,v in a.items()}
    keys=[k for k,val in diffs.items() if val!=0]
    def signature(state):
        s=hashlib.sha256()
        for k,v in state.items():
            s.update(k.encode())
            s.update(str(tuple(v.shape)).encode())
            s.update(v.detach().numpy().tobytes())
        return s.hexdigest()
    return dict(n=len(a),different=len(keys),keys=keys,max_delta=max(diffs.values()),
                reference=signature(a),actual=signature(b))
def main():
    tag,=sys.argv[1:]
    if tag not in ("AV04c","AV04c-r1"):
        raise ValueError(tag)
    torch.set_num_threads(1)
    torch.manual_seed(85002)
    route=Sequence()
    torch.manual_seed(85006)
    physical=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
    nn.init.zeros_(physical[-1].weight);nn.init.zeros_(physical[-1].bias)
    left=build("joint",prepared=False)
    right=build("independent",prepared=False)
    outcomes=dict(route=compare(route,left.route),physical=compare(physical,left.physical),
                  between_arms=compare(left.physical,right.physical))
    with (HERE/(tag+".json")).open("x",encoding="utf-8") as f:
        json.dump(outcomes,f,indent=2)
    print(tag,{k:v["different"] for k,v in outcomes.items()})
if __name__=="__main__":
    main()

