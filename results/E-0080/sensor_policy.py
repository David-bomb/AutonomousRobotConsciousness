"""Модель множества ходов и её физический актор. На входе только BlindView."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
GUARDED = ROOT/"results/E-0021/conditional/guarded"
sys.path[:0] = [str(ROOT),str(ROOT/"results/E-0018"),str(GUARDED)]
from policy import BlindView, MOVES, edges
from policy_impl import load_policy as load_driver

G05 = ROOT/"results/E-0021/conditional/runs/G05-u12.pt"
OFF = tuple(m.value for m in MOVES)
PAIRS = tuple(combinations(range(8),2))
SUBSETS = np.arange(1,256,dtype=np.int64)
BITS = ((SUBSETS[:,None]>>np.arange(8)) & 1).astype(np.float32)
CROSS = np.stack([BITS[:,i]*BITS[:,j] for i,j in PAIRS],axis=1)
# Геометрические каналы. Первые три после флага — длины до ближайшей службы
# данного вида через этот выход в оптимистической, известной и взвешенной сети.
G = 28
N = G + 9
GATE_FEATURES = 15


def legal(v):
    return tuple(i for i,(dx,dy) in enumerate(OFF) if "#" not in
                 (v.window[1+dy][1+dx],v.window[1][1+dx],v.window[1+dy][1]))


def geometry(v):
    if type(v) is not BlindView:
        raise TypeError("expected BlindView")
    h,w = len(v.memory),len(v.memory[0])
    x,y = v.position
    pos = y*w+x
    goal = (y+v.dy)*w+x+v.dx
    m = np.frombuffer("".join(v.memory).encode("ascii"),np.uint8)
    wall,unk = m==35,m==63
    sites = [np.flatnonzero(m==ord(s)) for s in "FR"]
    ids = legal(v)
    out = np.zeros((2,8,G),np.float32)
    if not ids:
        return out
    src,dst,p,q = edges(h,w)
    ok = ~(wall[src]|wall[dst]|wall[p]|wall[q]) & (src!=pos) & (dst!=pos)
    s,e,b,c = (z[ok] for z in (src,dst,p,q))
    spec = unk[s]|unk[e]|unk[b]|unk[c]
    start = [pos+OFF[i][0]+OFF[i][1]*w for i in ids]
    known = ~spec
    def distances(a,b,weights,unit):
        matrix = csr_matrix((weights,(a,b)),shape=(h*w,h*w))
        return np.minimum(511,dijkstra(matrix,indices=start,unweighted=unit))+1
    low = distances(s,e,np.ones(len(e)),True)
    obs = distances(s[known],e[known],np.ones(known.sum()),True)
    est = distances(s,e,1.0+1.25*spec,False)
    def lens(points):
        if not len(points):
            return np.full((len(ids),3),512.)
        return np.stack([np.min(a[:,points],1) for a in (low,obs,est)],1)
    groups = list(map(lens,sites))
    for k in range(2):
        sx = sites[k]%w-x
        sy = sites[k]//w-y
        for j,i in enumerate(ids):
            dx,dy = OFF[i]
            nx,ny = x+dx,y+dy
            near = int(np.argmin(np.maximum(abs(sx-dx),abs(sy-dy)))) if len(sx) else None
            window = v.memory[max(0,ny-1):ny+2]
            reveal = sum(r[max(0,nx-1):nx+2].count("?") for r in window)
            row = [1,*groups[k][j],*groups[1-k][j],low[j,goal],obs[j,goal],est[j,goal],
                   np.min(groups[k][:,0]),np.min(groups[k][:,1]),np.min(groups[k][:,2]),
                   len(sites[k]),len(sites[1-k]),v.dx/w,v.dy/h,dx,dy,
                   0 if near is None else sx[near]/w,0 if near is None else sy[near]/h,
                   (nx/w),(ny/h),reveal/9,unk.mean(),float(k),float(v.window[1][1] in "FR"),
                   float(v.moved and v.last_move is not None and v.last_move.value==(-dx,-dy) or False)]
            out[k,i] = row
    return out


def encode(raw, readings, kind, reveal):
    """Батч; raw и все оптимистические/известные длины получены без датчиков."""
    x = raw.clone()
    index = torch.arange(len(x),device=x.device)
    masked = readings.clone()
    for k,letter in enumerate("FR"):
        if letter not in reveal:
            masked[:,k] = -1
    d = masked[index,kind,None]
    other = masked[index,1-kind,None]
    low,known,est = x[:,:,1],x[:,:,2],x[:,:,3]
    impossible = (d>=0) & (low>d)
    certain = (d>0) & (d<512) & (known==d)
    prior = certain.float()*6.0-impossible.float()*6.0
    def repeat(a):
        return a.expand(-1,8)
    extra = torch.stack([repeat((d>=0).float()),repeat(torch.log1p(d.clamp(min=0))/5),
              repeat((other>=0).float()),repeat(torch.log1p(other.clamp(min=0))/5),
              torch.where(d>=0,(low-d).clamp(-12,12)/6,0.),
              torch.where(d>=0,(known-d).clamp(-12,12)/6,0.),
              torch.where(d>=0,(est-d).clamp(-12,12)/6,0.),
              impossible.float(),certain.float()],-1)
    x[:,:,1:15] = torch.log1p(x[:,:,1:15].clamp(max=512))/6
    return torch.cat([x,extra],dim=-1),prior


class MaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(N*8,192),nn.LayerNorm(192),nn.SiLU(),
                                nn.Linear(192,192),nn.SiLU())
        self.unary=nn.Linear(192,8)
        self.pair=nn.Linear(192,28)
        self.delta=nn.Linear(192,8)
        nn.init.zeros_(self.pair.weight)
        nn.init.zeros_(self.pair.bias)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.register_buffer("bits",torch.from_numpy(BITS))
        self.register_buffer("cross",torch.from_numpy(CROSS))
        self.register_buffer("subsets",torch.from_numpy(SUBSETS))

    def forward(self, inputs, prior, moves, head):
        h = self.body(inputs.flatten(1))
        u = self.unary(h)+prior
        if head == "delta":
            u = u+self.delta(h)
        values = u@self.bits.T
        if head == "joint":
            values = values+self.pair(h)@self.cross.T
        valid = (self.subsets[None,:] & moves[:,None]) == self.subsets[None,:]
        return values.masked_fill(~valid,-torch.inf)


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(GATE_FEATURES,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        # Уверенность в совете, доказанная удалённость адреса G05, сертификат кратчайшего пути.
        return (2*x[...,0]-1.25 -2*x[...,6]+.4*x[...,7]+self.net(x).squeeze(-1))


class Actor:
    def __init__(self, mask, gate, head="joint", reveal="FR", force=False):
        self.mask,self.gate = mask.eval(),gate.eval()
        self.head,self.reveal,self.force = head,reveal,force
        self.driver = load_driver(G05)

    @torch.no_grad()
    def alternatives(self,v):
        if type(v) is not BlindView:
            raise TypeError("expected BlindView")
        xx,base,target,_ = self.driver.inputs(v)
        scores = self.driver.net(torch.from_numpy(xx),torch.from_numpy(base)).numpy()
        a = int(scores.argmax())
        w = len(v.memory[0])
        x,y = v.position
        ty,tx = divmod(target,w)
        cell = v.memory[ty][tx]
        if (tx,ty)==(x+v.dx,y+v.dy) or cell not in "FR":
            return a,a,None,target,None
        k = "FR".index(cell)
        sensor = (v.fuel_distance,v.repair_distance)
        d = sensor[k]
        options = legal(v)
        if d is None or d == 0 or len(options)<2:
            return a,a,None,target,k
        raw = torch.from_numpy(geometry(v)[k:k+1])
        readings = torch.tensor([[z if z is not None else -1 for z in sensor]],dtype=torch.float32)
        inp,prior = encode(raw,readings,torch.tensor([k]),self.reveal)
        allowed = torch.tensor([sum(1<<j for j in options)])
        prob = self.mask(inp,prior,allowed,self.head).softmax(-1)
        marg = (prob@self.mask.bits)[0].numpy()
        top = max(options,key=lambda j:float(marg[j]))
        if a==top:
            return a,a,None,target,k
        # В каналах guarded G05: каждая четверка — gap, log-scaled length,
        # log-scaled minimum, reachable. Группы lower и known начинаются с 8 и 16.
        target_low = np.expm1(xx[options[0],10]*5)
        target_known = np.expm1(xx[options[0],18]*5)
        missing_near = float(target_low > d+.1)
        proved_near = float(d<200 and abs(target_known-d)<.1)
        count = sum(r.count(cell) for r in v.memory)
        feat = np.asarray([marg[top],marg[a],marg[top]-marg[a],
                 min(4,float(scores[a]-scores[top]))/4, float(k), np.log1p(d)/5,
                 missing_near,proved_near,min(count,10)/10,
                 np.log1p(sensor[1-k] or 0)/5, len(options)/8,
                 v.window[1][1] in "FR", np.log1p(max(abs(v.dx),abs(v.dy)))/5,
                 xx[a,7],xx[top,7]],np.float32)
        return a,top,feat,target,k

    @torch.inference_mode()
    def __call__(self,v):
        base,advice,features,_,_ = self.alternatives(v)
        if features is None:
            return MOVES[base]
        accept = self.force or self.gate(torch.from_numpy(features)).item()>=0
        return MOVES[advice if accept else base]

