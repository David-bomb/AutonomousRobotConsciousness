"""Use the incumbent's fitted remaining terminal risk to gate a sustained route."""
from functools import lru_cache
from pathlib import Path
if __package__:
    from .public_runtime import np,torch
    from .route_policy import region,action as propose
    from .option_actor import features,prediction,ACTORS
else:
    from public_runtime import np,torch
    from route_policy import region,action as propose
    from option_actor import features,prediction,ACTORS
from torch import nn

class Risk(nn.Module):
    def __init__(self,n):
        super().__init__();self.net=nn.Sequential(nn.Linear(n,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,2))
    def forward(self,x):return self.net(x)

@lru_cache(4000)
def inputs(v,h,b):
    x,m=features(v,h,b);t=prediction(v,h,b,'teacher-head.pt');y=prediction(v,h,b,'hybrid-head.pt');z=np.concatenate([x,t,y],axis=1)
    keep=[0,1,2,4,5,6,12,14,16,17,18,22,24,25,26,27,28,29,30,31,48,49,z.shape[1]-6,z.shape[1]-5,z.shape[1]-4,z.shape[1]-3]
    q=z[m][:,keep];brow=z[b,keep];return np.concatenate([z[b],q.max(0)-brow,q.mean(0)-brow]).astype(np.float32)

@lru_cache(1)
def weights():
    s=torch.load(Path(__file__).with_name('risk-head.pt'),map_location='cpu',weights_only=True);n=Risk(s['dim']);n.load_state_dict(s['weights']);return n.eval().requires_grad_(False)

@lru_cache(4096)
@torch.inference_mode()
def predict(v,h,b):return weights()(torch.from_numpy(inputs(v,h,b))).sigmoid().numpy()

MENU={}
for name,kind,threshold,gap,vote in [('low','actor-mixed',.30,18,False),('mid','actor-mixed',.46,18,False),('high','actor-mixed',.62,18,False),
    ('edge','actor-mixed',.78,13,False),('wide','actor-hybridwide',.42,24,False),('narrow','actor-hybridfirm',.55,12,False),
    ('vote','actor-mixed',.28,20,True),('votestrict','actor-mixed',.55,13,True)]:
    MENU['risk-'+name]=dict(type='risk',kind=kind,cut=threshold,margin=gap,vote=vote)

def action(v,h,b,c):
    reg=region(v)
    if reg is None or reg[0] or min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)>c['margin']:return b
    a=propose(v,h,b,ACTORS[c['kind']]);
    if a==b:return b
    if c['vote'] and propose(v,h,b,ACTORS['actor-hybridwide'])!=a:return b
    risk,immediate=predict(v,h,b)
    return a if .72*risk+.28*immediate>=c['cut'] else b
