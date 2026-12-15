"""V82-AUDIT-1. Read the actual gate feature after injecting a controlled scenario panel."""
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE.parent),str(ROOT/"results/E-0018"),str(ROOT)]
import policy_impl as actual

view=actual.BlindView(memory=("???????","???????","??...??","??...??","??...??","???????","???????"),
                      window=("...","...","..."),position=(3,3),dx=2,dy=2,
                      fuel_distance=None,repair_distance=None,last_move=None,moved=None)
boards=np.ones((4,7,7),dtype=np.uint8)
for i in range(4):
    boards[i,0,i]=0
search=SimpleNamespace(boards=boards,stats=[0,0,0,actual.base.YES])
u=np.zeros((4,8,8,8),dtype=np.float32)
keys=np.zeros((4,8,6),dtype=int)
for i,b in enumerate((0,1,1,1)):
    keys[i,:,0]=b
    u[i,:,:,b]=1
torch.manual_seed(82000)
net=actual.Model().eval()
actor=actual.Policy(net)
with patch.object(actual.base,"search",return_value=search), \
     patch.object(actual.base,"equalities",return_value=np.ones((4,2),dtype=bool)), \
     patch.object(actual.base,"panel_features",return_value=(np.zeros((8,20),dtype=np.float32),None,None)), \
     patch.object(actual,"table",return_value=(u,keys,np.zeros_like(u,dtype=np.uint32))):
    _,features,_=actor.features(view,("long","short","open"))
values={mode:float(x[121]) for mode,(_,x) in features.items()}
assert values=={"long":.25,"short":.25,"open":0.0}
report=dict(mode_feature_121=values,source_sha=sha256(Path(actual.__file__).read_bytes()).hexdigest(),
            replaced=["E56 search/equalities/panel features","hypothetical outcome and key table"],
            executed=["features","reduce_tree","gate input assembly"])
with (HERE/"V82-AUDIT-1-fraction.json").open("x",encoding="utf-8") as file:
    json.dump(report,file,indent=2)
print(json.dumps(report))
