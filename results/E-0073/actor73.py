"""A memoryless physical policy. The only argument at action time is BlindView."""
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
import time

from sampler import HERE,lattice,population,np
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent/"E-0065"),str(ROOT),str(HERE.parent/"E-0018")]
from policy_impl import guarded,torch,nn,sha
from tree import ex,physical_graph,first_move,dijkstra
from policy import MOVES,BlindView

G_PATH=HERE.parent/"E-0021/conditional/runs/G05-u12.pt"
GH="a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"

@lru_cache(maxsize=1)
def fixed():
    if sha(G_PATH)!=GH:raise ValueError("G05 hash")
    net=guarded.PhysicalNet()
    net.load_state_dict(torch.load(G_PATH,map_location="cpu",weights_only=True))
    return net.requires_grad_(False).eval()

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.turn=nn.Sequential(nn.Linear(8,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.turn[-1].weight);nn.init.zeros_(self.turn[-1].bias)
    def forward(self,x,base):
        return base+2*self.turn(x).squeeze(-1).tanh()

def fresh():
    torch.manual_seed(7302)
    return Head().eval()
def load_head(path):
    head=Head();head.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return head.eval()
def layout(memory,goal):
    h,w=len(memory),len(memory[0])
    cells=np.frombuffer("".join(memory).encode(),np.uint8).reshape(h,w).copy()
    cells.flat[goal]=ord("B");opts={}
    for px in (0,1):
        for py in (0,1):
            for frame in (0,1):
                fit=ex.candidate(cells,px,py,frame)
                if fit is not None:opts.setdefault(fit[0].tobytes(),(fit,frame))
    if len(opts)!=1:return None,"ambiguous" if opts else "incompatible"
    (nodes,doors,evidence),frame=next(iter(opts.values()))
    f=ex.Forest(cells,nodes,doors,evidence,frame)
    if f.cyclic:return None,"cycle"
    if not f.connected:return None,"disconnected"
    node=np.flatnonzero(nodes)
    if len(node)>160:return None,"oversize"
    hh,ww=np.where(nodes)
    edges=lattice(len(np.unique(ww)),len(np.unique(hh)))
    door=(node[edges[:,0]]+node[edges[:,1]])//2
    kind=np.where(cells.flat[door]==ord("?"),0,np.where(cells.flat[door]==ord("#"),-1,1)).astype(np.int32)
    sites=tuple(np.flatnonzero(cells.ravel()==ord(k)) for k in "FR")
    seed=int.from_bytes(hashlib.sha256(np.asarray([h,w],dtype="<i4").tobytes()+cells.tobytes()).digest()[:8],"little")
    return World(f,node,door,edges,kind,sites,seed),"compatible"

class World:
    def __init__(self,f,node,door,edges,kind,sites,seed):
        self.f,self.node,self.door,self.edges,self.kind,self.sites,self.seed=f,node,door,edges,kind,sites,seed
        self.draw=lru_cache(maxsize=2)(self._draw)
        self.inside=lru_cache(maxsize=16)(f.inside)
    def _draw(self,arm):
        trees,ws,d=population(len(self.node),self.edges,self.kind,arm,self.seed)
        graphs=[]
        for t,w in zip(trees,ws):
            if w<=0:continue
            road=np.zeros(self.f.shape,bool);road.flat[self.node]=True;road.flat[self.door[t.astype(bool)]]=True
            graphs.append((physical_graph(road),w))
        return graphs,d
    def answer(self,pos,target,readings,arm):
        m=np.zeros(8,np.float64);sc,tc=self.f.labels[[pos,target]]
        if pos==target or min(sc,tc)<0:return None,dict(reason="bad_endpoint",eligible=False)
        if sc==tc:
            _,first=self.inside(pos);m[first[target]]=1.
            return m,dict(reason="fixed",eligible=False,match=0.,relative_ess=1.)
        graphs,diag=self.draw(arm)
        if not graphs:return None,dict(reason="extinct",eligible=True,**diag)
        matched=0.
        for g,w in graphs:
            dist,pred=dijkstra(g,indices=pos,unweighted=True,return_predecessors=True)
            estimate=tuple(int(min(dist[s])) if len(s) else None for s in self.sites)
            same=estimate==readings
            if same:matched+=w
            m[first_move(pred,pos,target,self.f.shape[1])]+=w*(4 if same else 1)
        return m/m.sum(),dict(reason="sample",eligible=True,match=float(matched),relative_ess=diag["final_ess"]/8,**diag)

class Policy:
    def __init__(self,head,arm):
        if arm not in ("G","U"):raise ValueError(arm)
        self.head,self.arm=head,arm
        self.guard=guarded.GuardedPolicy(fixed())
        self.world=lru_cache(maxsize=3)(layout)
        self.encode=lru_cache(maxsize=128)(self._encode)
    @torch.no_grad()
    def _encode(self,v):
        if type(v) is not BlindView:raise TypeError("BlindView required")
        x,prior,_,target=self.guard.inputs(v);target=int(target)
        logits=fixed()(torch.from_numpy(x),torch.from_numpy(prior)).numpy().astype(np.float64)
        pg=np.exp(logits-logits.max());pg/=pg.sum()
        px,py=v.position;w=len(v.memory[0]);pos=py*w+px;goal=(py+v.dy)*w+px+v.dx
        world,why=self.world(v.memory,goal)
        m=None;d=dict(reason=why,eligible=False)
        if world is not None:m,d=world.answer(pos,target,(v.fuel_distance,v.repair_distance),self.arm)
        proposal=np.zeros(8) if m is None else m
        mixed=pg if m is None else .55*pg+.45*proposal
        features=np.column_stack([pg,proposal,pg==pg.max(),np.full(8,d["reason"]=="fixed"),
                    np.full(8,m is not None),np.full(8,d.get("match",0.)),np.full(8,d.get("relative_ess",0.)),np.arange(8)>=4]).astype(np.float32)
        base=np.full(8,-10000.,np.float32);mask=mixed>0;base[mask]=np.log(mixed[mask])
        return features,base,target,d
    @torch.no_grad()
    def output(self,v):
        x,b,_,_=self.encode(v)
        return self.head(torch.from_numpy(x),torch.from_numpy(b)).numpy()
    def __call__(self,v):return MOVES[int(self.output(v).argmax())]

def load_policy(weights_path):
    torch.set_num_threads(1)
    return Policy(load_head(weights_path),"G")
