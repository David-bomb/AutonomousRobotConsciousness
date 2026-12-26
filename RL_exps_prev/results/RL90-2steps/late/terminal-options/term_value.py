"""Option values learned from exact physical suffix returns at shared observed prefixes."""
from functools import lru_cache
from pathlib import Path
if __package__:
    from .public_runtime import np,torch
    from .route_policy import MENU,action,board
    from .option_actor import features
else:
    from public_runtime import np,torch
    from route_policy import MENU,action,board
    from option_actor import features
from torch import nn
HERE=Path(__file__).resolve().parent
EXPERTS=("parent","exit","joint","slowplan","plan","planfirm")
@lru_cache(4096)
def option_inputs(v,h,b):
    raw,mask=features(v,h,b);route,info,legal=board(v,h)
    active=[b]+[action(v,h,b,MENU[n]) for n in EXPERTS[1:]]
    rows=[]
    for k,a in enumerate(active):
        # Separate the public state shared by all options from the change, if any,
        # in the chosen action. A common first action can have different future returns.
        keep=[0,1,2,3,4,5,6,12,14,15,17,18,22,24,25,26,29,30,31,48,49]
        context=[v.fuel/100,v.health/100,(v.fuel-v.fuel_distance)/35,(2*v.health-1-v.repair_distance)/50,
                 info[4],info[5],min(info[0],110)/100,min(info[1],110)/100,info[3]/60,raw[b,-2]]
        rows.append([*context,float(a!=b),*raw[a,keep],*(raw[a,keep]-raw[b,keep]),*np.eye(len(EXPERTS))[k]])
    return np.array(rows,np.float32),active
class ValueNet(nn.Module):
    def __init__(self,d):
        super().__init__();self.net=nn.Sequential(nn.Linear(d,32),nn.LayerNorm(32),nn.SiLU(),nn.Linear(32,20),nn.SiLU(),nn.Linear(20,1))
    def forward(self,x):return self.net(x).squeeze(-1)
@lru_cache(1)
def load():
    pack=torch.load(HERE/"terminal-value.pt",map_location="cpu",weights_only=True)
    m=ValueNet(pack["dim"]);m.load_state_dict(pack["weights"]);return m.eval().requires_grad_(False)
@lru_cache(4096)
@torch.inference_mode()
def predict(v,h,b):
    x,actions=option_inputs(v,h,b);q=load()(torch.from_numpy(x)).sigmoid().numpy()
    return q,actions
def select(v,h,b,conf):
    q,actions=predict(v,h,b);j=int(q.argmax())
    return actions[j] if q[j]-q[0]>=conf["cut"] else b
