"""Fit action viability and shortest feasible first-leg moves; combine their scores with wave9."""
from functools import lru_cache
from pathlib import Path
if __package__:
    from .runtime_local import np,torch
    from .features import packed,ordinary
else:
    from runtime_local import np,torch
    from features import packed,ordinary
from torch import nn
HERE=Path(__file__).resolve().parent
class Net(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(dim,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.output=nn.Sequential(nn.Linear(64,40),nn.SiLU(),nn.Linear(40,2))
    def forward(self,x,m):
        z=self.local(x)
        pool=z.masked_fill(~m[:,:,None],-1e3).amax(1)
        return self.output(torch.cat([z,pool[:,None].expand_as(z)],-1))
@lru_cache(8)
def network(mode):
    d=torch.load(HERE/(mode+".pt"),map_location="cpu",weights_only=True)
    model=Net(d["dim"]);model.load_state_dict(d["net"]);model.requires_grad_(False).eval()
    return model
@torch.inference_mode()
def predict(mode,x,m):
    return network(mode)(torch.as_tensor(x),torch.as_tensor(m)).sigmoid().numpy()
def predictions(v,h,modes,truth=None):
    xs,ev=packed(v,h,modes,truth)
    if xs is None:return {}
    _,base,mask=ordinary(v,h)
    return {name:(predict(name,x[None],mask[None])[0],base,mask) for name,x in xs.items()}
VARIANTS={"safe":(.45,.62,.56),"narrow":(.27,.58,.40),"mid":(.15,.50,.25),"open":(.06,.43,.13),
          "risk":(.16,.50,.12),"opt":(.20,.55,.14)}
def action(pack,variant):
    pred,base,mask=pack;own=int(base.argmax());sv,op=pred.T
    threshold,good,penalty=VARIANTS[variant]
    if variant=="risk":guide=.9*sv+.1*op
    elif variant=="opt":guide=.20*sv+.80*op
    else:guide=.65*sv+.35*op
    gap=np.clip((base-base[own])/max(.4,float(base[mask].std())),-5,0)
    val=guide+penalty*gap
    b=int(np.where(mask,val,-100).argmax())
    return b if val[b]-val[own]>=threshold and guide[b]>=good else own
