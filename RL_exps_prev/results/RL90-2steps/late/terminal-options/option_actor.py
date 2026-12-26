"""Observable per-action route representation and terminal option selectors."""
from functools import lru_cache
from pathlib import Path
if __package__:
    from .public_runtime import np,torch,MOVES
    from .route_policy import region,board
    from .front import boundary,sensor
else:
    from public_runtime import np,torch,MOVES
    from route_policy import region,board
    from front import boundary,sensor
from torch import nn
HERE=Path(__file__).resolve().parent
@lru_cache(4000)
def features(v,h,b):
    x,info,mask=board(v,h);front=boundary(v);sp=sensor(v,h);w=len(v.memory[0]);ht=len(v.memory)
    p=v.position;df,dr=v.fuel_distance,v.repair_distance;sf=v.fuel-df;sr=2*v.health-1-dr
    xx=x.copy();xx[:,2]/=12;xx[:,16]/=30;xx[:,20:22]/=100
    geom=[min(float(info[0]),110)/100,min(float(info[1]),110)/100,min(float(info[2]),110)/100,float(info[3])/60,
          info[4],info[5],np.log1p(info[6])/3,v.fuel/100,v.health/100,df/80,dr/80,sf/45,sr/60,float(sf<0),float(sr<0),
          v.dx/35,v.dy/35,(w+ht)/70,sum(l.count("?") for l in v.memory)/(w*ht),float(region(v)[0])]
    rows=[]
    for i,m in enumerate(MOVES):
        dx,dy=m.value;nx,ny=p[0]+dx,p[1]+dy
        unknown=sum(v.memory[j][k]=="?" for j in range(max(0,ny-1),min(ht,ny+2)) for k in range(max(0,nx-1),min(w,nx+2)))
        rows.append([float(i==b),float(m==v.last_move),dx*np.sign(v.dx),dy*np.sign(v.dy),unknown/5.,
                     int((nx%2)==(ny%2)),dx,dy,*geom])
    return np.concatenate((xx,front,sp,np.asarray(rows)),axis=1).astype(np.float32),mask
class Head(nn.Module):
    def __init__(self,dim,n):
        super().__init__()
        self.a=nn.Sequential(nn.Linear(dim,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.out=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,n))
    def forward(self,x,mask):
        z=self.a(x);pool=z.masked_fill(~mask[:,:,None],-1e3).amax(1)
        return self.out(torch.cat((z,pool[:,None].expand_as(z)),-1))
@lru_cache(6)
def load_head(file):
    p=torch.load(HERE/file,map_location="cpu",weights_only=True);m=Head(p["dim"],p["outputs"])
    m.load_state_dict(p["weights"]);return m.eval().requires_grad_(False)
@lru_cache(4000)
@torch.inference_mode()
def prediction(v,h,b,file):
    x,m=features(v,h,b);return load_head(file)(torch.from_numpy(x[None]),torch.as_tensor(m[None])).sigmoid()[0].numpy()
ACTORS={
    "actor-goal":dict(type="learned",kind="teacher",margin=0,safe=False,cut=.17,mix=.65),
    "actor-mixed":dict(type="learned",kind="teacher",margin=13,safe=False,cut=.18,mix=.48),
    "actor-firm":dict(type="learned",kind="teacher",margin=20,safe=False,cut=.40,mix=.52),
    "actor-greedy":dict(type="learned",kind="teacher",margin=20,safe=False,cut=.05,mix=.50),
    "actor-risk":dict(type="learned",kind="teacher",margin=7,safe=True,cut=.22,mix=.78),
    "actor-value":dict(type="learned",kind="terminal",margin=14,safe=False,cut=.16,mix=.60),
    "actor-valuefirm":dict(type="learned",kind="terminal",margin=8,safe=False,cut=.33,mix=.72),
    "actor-valueopen":dict(type="learned",kind="terminal",margin=24,safe=False,cut=.07,mix=.42)}
for _name,_cut,_gap,_blend in [('hybrid',.21,15,.60),('hybridfirm',.40,9,.55),('hybridgoal',.16,0,.65),('hybridwide',.27,24,.4)]:
    ACTORS['actor-'+_name]=dict(type='learned',kind='hybrid',margin=_gap,safe=False,cut=_cut,mix=_blend)
def choose(v,h,b,cfg):
    r=region(v)
    if r is None or (r[0] and not cfg["safe"]):return b
    if min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)>cfg["margin"]:return b
    if cfg["kind"]=="terminal":
        if __package__:from .term_value import select
        else:from term_value import select
        return select(v,h,b,cfg)
    if cfg['kind']=='hybrid':
        q=prediction(v,h,b,'hybrid-head.pt');base=prediction(v,h,b,'teacher-head.pt')
        guide=cfg['mix']*q[:,0]+(1-cfg['mix'])*(.52*base[:,0]+.48*base[:,1]);mask=features(v,h,b)[1]
        a=int(np.where(mask,guide,-10).argmax());return a if guide[a]-guide[b]>cfg['cut'] else b
    scores=prediction(v,h,b,"teacher-head.pt");mix=cfg["mix"]
    guide=mix*scores[:,0]+(1-mix)*scores[:,1]
    if min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)<0:guide+=.16*scores[:,2]
    mask=features(v,h,b)[1];a=int(np.where(mask,guide,-10).argmax())
    return a if guide[a]-guide[b]>cfg["cut"] else b
