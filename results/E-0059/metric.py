"""Symmetric costs on the public grid, with optional calibration from two current ranges."""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn

from itinerary_base import Network,RouteEncoder,geometry
from policy import BlindView,MOVES,OFFSETS,edges

MODES=("learned","calibrated","half-calibrated","half")


class CostNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for channels,dilation in zip((11,24,24,24),(1,2,4,8)):
            layers.extend((nn.Conv2d(channels,24,3,padding=dilation,dilation=dilation),nn.ReLU()))
        self.encoder=nn.Sequential(*layers)
        self.output=nn.Conv2d(24,4,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,image):
        return self.output(self.encoder(image))


class Board:
    def __init__(self,memory,goal):
        h=len(memory);w=len(memory[0]);self.w=w;self.n=h*w
        cells=np.frombuffer("".join(memory).encode("ascii"),np.uint8)
        wall=cells==ord("#");unknown=cells==ord("?")
        xx=np.arange(self.n)%w;yy=np.arange(self.n)//w
        wall_fraction=wall.sum()/max(1,(~unknown).sum())
        self.image=np.stack((unknown,wall,~(wall|unknown),cells==ord("F"),cells==ord("R"),
                             np.arange(self.n)==goal,2*xx/max(1,w-1)-1,2*yy/max(1,h-1)-1,
                             1-2*(xx%2),1-2*(yy%2),np.full(self.n,wall_fraction))).astype(np.float32).reshape(11,h,w)
        start,end,s1,s2=edges(h,w)
        ok=~(wall[start]|wall[end]|wall[s1]|wall[s2])
        self.start,self.end,self.s1,self.s2=(a[ok] for a in (start,end,s1,s2))
        dx=xx[self.end]-xx[self.start];dy=yy[self.end]-yy[self.start]
        diagonal=(dx!=0)&(dy!=0)
        self.kind=np.where(dy==0,0,np.where(dx==0,1,np.where(dx==dy,2,3))).astype(np.int64)
        self.diagonal=diagonal
        uncertain=unknown[self.start]|unknown[self.end]|unknown[self.s1]|unknown[self.s2]
        self.penalty=uncertain*(.32+wall_fraction*(.85+1.4*diagonal))
        self.edge_at=np.full((self.n,9),-1,np.int32)
        self.edge_at[self.start,(dy+1)*3+dx+1]=np.arange(len(self.start))
        self.sites=np.r_[goal,np.flatnonzero(cells==ord("F")),np.flatnonzero(cells==ord("R"))]
        self.types=np.r_[0,np.ones((cells==ord("F")).sum(),int),np.full((cells==ord("R")).sum(),2,int)]

    def penalties(self,net):
        device=next(net.parameters()).device
        image=torch.as_tensor(self.image,device=device).unsqueeze(0)
        z=net(image).reshape(4,self.n)
        k,s,t,c,d=[torch.as_tensor(v,device=device) for v in (self.kind,self.start,self.end,self.s1,self.s2)]
        # On an axial step the supports duplicate its endpoints, so four terms also give their mean.
        score=((z[k,s]+z[k,t])+(z[k,c]+z[k,d]))*.25
        base=torch.as_tensor(self.penalty,device=device)
        return base*torch.exp(3*(score/3).tanh())

    def graph(self,penalty):
        return csr_matrix((1+penalty,(self.start,self.end)),shape=(self.n,self.n))

    def traces(self,pred,source_row,positions,*,sources):
        """Flatten the active shortest paths for a group of (source row, target cell) queries."""
        p=np.array(positions,dtype=np.int64,copy=True);sr=np.asarray(source_row,dtype=np.int64)
        src=np.asarray(sources)[sr];ids=[];groups=[]
        live=np.flatnonzero(p!=src)
        while len(live):
            previous=pred[sr[live],p[live]]
            valid=previous>=0
            live=live[valid];previous=previous[valid]
            if not len(live):break
            current=p[live]
            dx=previous%self.w-current%self.w;dy=previous//self.w-current//self.w
            edge=self.edge_at[current,(dy+1)*3+dx+1]
            if (edge<0).any():raise ValueError("predecessor outside observed graph")
            ids.append(edge);groups.append(live);p[live]=previous
            live=live[p[live]!=src[live]]
        if not ids:return np.empty(0,np.int64),np.empty(0,np.int64)
        return np.concatenate(ids).astype(np.int64),np.concatenate(groups)

    def field(self,penalty,position,readings,calibrate):
        scale=np.zeros(4)
        if calibrate and any(d is not None and d>0 for d in readings):
            for _ in range(2):
                adj=penalty*np.exp(scale[self.kind])
                dis,pred=dijkstra(self.graph(adj),indices=self.sites,return_predecessors=True)
                eq=[];errors=[]
                for k,reading in enumerate(readings,1):
                    ids=np.flatnonzero(self.types==k)
                    if not len(ids) or reading is None or reading==0:continue
                    idx=ids[np.argmin(dis[ids,position])]
                    expected=dis[idx,position]
                    if not np.isfinite(expected):continue
                    path,_=self.traces(pred,[idx],[position],sources=self.sites)
                    derivative=np.bincount(self.kind[path],weights=adj[path],minlength=4)
                    if not np.any(derivative):continue
                    eq.append(derivative/max(1,reading));errors.append((reading-expected)/max(1,reading))
                if not eq:break
                design=np.array(eq)
                step=np.linalg.solve(design.T@design+.25*np.eye(4),design.T@errors-.25*scale)
                scale=np.clip(scale+step,-1,1)
        return np.minimum(1e4,dijkstra(self.graph(penalty*np.exp(scale[self.kind])),indices=self.sites)),scale


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.cost=CostNet()
        self.route=Network()
        self.register_buffer("variant",torch.tensor(0))

    def forward(self,features,prior):
        return self.route(features,prior)


class Encoder:
    def __init__(self,model,mode):
        self.model=model;self.mode=mode
        self.route=RouteEncoder()
        self.geometry=self.route.geometry
        self.board=lru_cache(maxsize=3)(self._prepare)
        self.fixed=lru_cache(maxsize=3)(self._fixed)
        self.encode=lru_cache(maxsize=128)(self._encode)

    @torch.no_grad()
    def _prepare(self,memory,goal):
        board=Board(memory,goal)
        penalty=board.penalties(self.model.cost).cpu().numpy().astype(float)
        if self.mode.startswith("half"):penalty=.5*(penalty+board.penalty)
        return board,penalty

    def _fixed(self,memory,goal):
        board,penalty=self.board(memory,goal)
        return board.field(penalty,0,(None,None),False)[0]

    def _encode(self,v):
        if type(v) is not BlindView:raise TypeError("expected BlindView")
        if self.mode=="off":return self.route.encode(v)
        x,y=v.position;w=len(v.memory[0]);goal=(y+v.dy)*w+x+v.dx
        board,penalty=self.board(v.memory,goal)
        if "calibrated" in self.mode:
            costs,_=board.field(penalty,y*w+x,(v.fuel_distance,v.repair_distance),True)
        else:
            costs=self.fixed(v.memory,goal)
        baseline=self.geometry(v.memory,goal)
        if not np.array_equal(board.sites,baseline[2]):raise ValueError("inconsistent station order")
        old=self.route.geometry
        try:
            self.route.geometry=lambda memory,g:(costs,*baseline[1:])
            return self.route._encode(v)
        finally:
            self.route.geometry=old


class Policy:
    def __init__(self,model):
        self.model=model.eval()
        self.encoder=Encoder(model,MODES[int(model.variant)])

    @torch.no_grad()
    def __call__(self,v):
        features,prior=self.encoder.encode(v)
        return MOVES[int(self.model(torch.from_numpy(features),torch.from_numpy(prior)).argmax())]


def load_policy(weights_path):
    model=Model()
    model.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(model)
