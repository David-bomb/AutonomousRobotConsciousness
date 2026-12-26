"""A single memoryless score function for the eight moves, conditioned only on BlindView.

A frame is a pair of signed perpendicular unit vectors (u,v). In each frame the two
slots denote u and u+v. Each physical move occurs twice. Averaging over its stabilizer
removes the arbitrary choice of orientation; no score is forbidden or overwritten.
"""
from __future__ import annotations
import re
from typing import NamedTuple
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from maze.interface import Move
from policy import BlindView

MOVES = tuple(Move)
OFFSETS = tuple(m.value for m in MOVES)
SIDE = 64
MAX_POSTS = 18
SYMBOLS = '?#.ABFR'
LUT = np.zeros(256,np.uint8)
for i,c in enumerate(SYMBOLS,1):
    LUT[ord(c)] = i
STATIONS = re.compile(b'[FR]')


class Encoded(NamedTuple):
    grid: np.ndarray
    geo: tuple
    window: np.ndarray
    posts: np.ndarray


def encode(view):
    if type(view) is not BlindView:
        raise TypeError('Only the nine public fields of BlindView are admitted')
    h,w = len(view.memory),len(view.memory[0])
    if not 0 < max(h,w) <= SIDE or min(h,w)<1 or any(len(r)!=w for r in view.memory):
        raise ValueError('canvas')
    raw = ''.join(view.memory).encode('ascii')
    cells = LUT[np.frombuffer(raw,dtype=np.uint8)].reshape(h,w)
    window = LUT[np.frombuffer(''.join(view.window).encode('ascii'),dtype=np.uint8)]
    x,y = view.position
    if not (0<=x<w and 0<=y<h and 0<=x+view.dx<w and 0<=y+view.dy<h
            and len(view.window)==3 and all(len(row)==3 for row in view.window)
            and cells.min()>0 and window.min()>0):
        raise ValueError('out-of-range position, window or cell')
    u,v = view.last_move.value if view.last_move is not None else (0,0)
    fd = -1 if view.fuel_distance is None else view.fuel_distance
    rd = -1 if view.repair_distance is None else view.repair_distance
    geom = (x,y,view.dx,view.dy,w,h,u,v,-1 if view.moved is None else int(view.moved),fd,rd)
    posts = np.zeros((MAX_POSTS,3),np.int16)
    for i,match in enumerate(STATIONS.finditer(raw)):
        if i==MAX_POSTS:
            raise ValueError('more stations than the registered open panels')
        j = match.start()
        posts[i] = (j%w,j//w,1 if raw[j]==70 else 2)
    return Encoded(cells,geom,window,posts)


def batch(items, device='cuda'):
    n = len(items)
    canvas = np.zeros((n,SIDE,SIDE),np.uint8)
    geo = np.empty((n,11),np.int16)
    local = np.empty((n,9),np.uint8)
    sites = np.empty((n,MAX_POSTS,3),np.int16)
    for i,(grid,g,w,p) in enumerate(items):
        canvas[i,:grid.shape[0],:grid.shape[1]] = grid
        geo[i],local[i],sites[i] = g,w,p
    return tuple(torch.from_numpy(a).to(device,non_blocking=True) for a in (canvas,geo,local,sites))


def orientations():
    return np.array([(a,b)for a in OFFSETS[:4]for b in OFFSETS[:4]
                     if a[0]*b[0] + a[1]*b[1]==0],np.int64)


def frames(axes):
    grid = np.array([(x,y)for y in (-1,0,1)for x in (-1,0,1)])
    offsets = grid[None] @ axes
    window = offsets @ np.array([1,3]) + 4
    # Eight adjacent cells and a sparse 5x5 rim reveal exploration around the agent.
    rim = np.array([(x,y) for y in range(-2,3)for x in range(-2,3)if max(abs(x),abs(y))==2])
    points = np.concatenate((offsets,rim[None] @ axes),axis=1)
    table = [[] for _ in MOVES]
    for i,(u,v) in enumerate(axes):
        table[OFFSETS.index(tuple(u))].append(2*i)
        table[OFFSETS.index(tuple(u+v))].append(2*i+1)
    assert all(len(row)==2 for row in table)
    return window,points,np.array(table)


class Navigator(nn.Module):
    """D4-invariant kernel on the full masked canvas, followed by shared oriented readouts."""
    def __init__(self, channels=6, hidden=96):
        super().__init__()
        def fixed(key,x):
            self.register_buffer(key,torch.as_tensor(x),persistent=False)
        axis=orientations()
        win,points,action=frames(axis)
        fixed('rotation',torch.tensor(axis,dtype=torch.float32).transpose(1,2))
        fixed('order',torch.tensor(win,dtype=torch.long))
        fixed('offset',torch.tensor(points,dtype=torch.long))
        fixed('pairs',torch.tensor(action,dtype=torch.long))
        fixed('pixel',torch.arange(SIDE*SIDE,dtype=torch.long))
        fixed('symbols',torch.cat([torch.zeros(1,7),torch.eye(7)],dim=0))
        fixed('boundary',torch.tensor([[2,1,2],[1,0,1],[2,1,2]]).reshape(-1))
        fixed('kernel_basis',F.one_hot(self.boundary,num_classes=3).float().T.contiguous())
        # Padding has zero memory; the actual 3x3 window still reports a wall beyond a border.
        fixed('rim_table',torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
                                       [0.,0.,1.],[0.,0.,1.],[0.,0.,1.],[0.,0.,1.]]))
        self.channels=channels
        self.kernel = nn.Parameter(torch.empty(channels,9,3))
        self.bias = nn.Parameter(torch.zeros(channels))
        nn.init.normal_(self.kernel,0.,.11)
        # Attention sees only coordinates stored in memory, the two current
        # distance sensors, and goal offsets. No shortest-path query is possible.
        self.keys = nn.Sequential(nn.Linear(14,24),nn.SiLU(),nn.Linear(24,3))
        self.fuse = nn.Sequential(nn.Linear(channels*10 + 63 + 48 + 32 + 18,hidden),
                                  nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,2))

    def features(self, grid, geo):
        flat=grid.flatten(1)
        x,y,dx,dy,w,h=geo[:,:6].long().unbind(1)
        mask=(flat!=0).reshape(-1,1,SIDE,SIDE)
        agent=self.pixel[None,:]==(y*SIDE+x)[:,None]
        goal=self.pixel[None,:]==((y+dy)*SIDE+x+dx)[:,None]
        image=torch.cat((self.symbols[flat.long()],agent[:,:,None],goal[:,:,None]),2)
        image=image.transpose(1,2).reshape(-1,9,SIDE,SIDE)*mask
        weight=(self.kernel@self.kernel_basis).reshape(self.channels,9,3,3)
        encoded=F.relu(F.conv2d(image,weight,self.bias,padding=1))*mask
        return encoded,mask

    def read(self, grid, geo):
        image,mask=self.features(grid,geo)
        g=geo.long()
        x,y,w,h=[g[:,i,None,None]for i in (0,1,4,5)]
        px=x+self.offset[None,:,:,0]
        py=y+self.offset[None,:,:,1]
        valid=(px>=0)&(py>=0)&(px<w)&(py<h)
        ind=(py*SIDE+px).clamp(0,SIDE*SIDE-1)
        n=grid.shape[0]
        selected=ind[:,:,:9].reshape(n,1,-1).expand(-1,self.channels,-1)
        near=image.flatten(2).gather(2,selected)
        near=near.reshape(n,self.channels,8,9).permute(0,2,3,1)*valid[:,:,:9,None]
        rim=grid.flatten(1).gather(1,ind[:,:,9:].reshape(n,-1)).reshape(n,8,16)
        rim=self.rim_table[rim.long()]*valid[:,:,9:,None]
        pooled=image.sum((2,3))/mask.sum((2,3)).clamp(min=1)
        return near.flatten(2),rim.flatten(2),pooled[:,None,:].expand(-1,8,-1)

    def sites(self, g, sites):
        loc=sites[:,:,:2]-g[:,None,:2]
        present=sites[:,:,2]>0
        isf=sites[:,:,2]==1
        length=torch.where(isf,g[:,None,9],g[:,None,10])
        goal=g[:,None,2:4]
        # All geometry here is relative to the current position or B.
        d=loc.abs().amax(2)
        r=loc.square().sum(2).sqrt().clamp(min=1)
        gd=goal.abs().amax(2)
        gr=goal.square().sum(2).sqrt().clamp(min=1)
        between=(loc-goal).abs().amax(2)
        cosine=(loc*goal).sum(2)/(r*gr)
        data=torch.stack((isf.float(),(d==0).float(),(d==1).float(),1/(1+d),
                          d/32,between/32,gd.expand_as(d)/32,cosine,
                          (d+between-gd)/16,(d/(1+gd)).clamp(max=3),
                          length/32,(length-d).clamp(-8,8)/8,(length==d).float(),(d<=length).float()),2)
        # A null site gives zero on panels without stations. Padded sites never contribute.
        logits=self.keys(data)
        a=torch.cat([logits.masked_fill(~present[:,:,None],-1e4),torch.zeros_like(logits[:,:1])],1)
        alpha=a.softmax(1)[:,:-1]
        val=torch.cat([loc/r[:,:,None],loc.clamp(-1,1)],2)
        vectors=(alpha.transpose(1,2)@val).reshape(len(g),6,2)
        return vectors.reshape(len(g),1,-1,2)@self.rotation[None], alpha.sum(1)

    def forward(self, grid, geo, window, sites):
        n=len(grid)
        near,rim,pool=self.read(grid,geo)
        local=self.symbols[window.long()[:,self.order]].flatten(2)
        g=geo.float()
        pos,goal,extent,prev=g[:,:2],g[:,2:4],g[:,4:6],g[:,6:8]
        sites_out,site_conf=self.sites(g,sites.float())
        # Two oriented pairs per head, plus the mass assigned to actual stations.
        site_embed=torch.cat((sites_out.flatten(2),site_conf[:,None,:].expand(-1,8,-1)),2)
        radius=goal.abs().amax(1,keepdim=True).clamp(min=1)
        center=(2*pos-extent+1)/(extent-1).clamp(min=1)
        vectors=torch.stack((center,goal/32,goal/radius,goal.sign(),goal.clamp(-3,3)/3,prev),1)
        oriented=(vectors[:,None,:,:]@self.rotation[None]).flatten(2)
        width=(extent[:,None,None,:]@self.rotation.abs()[None]).squeeze(2)/64
        along=oriented[:,:,4:6]
        diag=(along[:,:,:1]+along[:,:,1:2])
        dr=g[:,9:11]
        distance=torch.cat((dr.clamp(min=0)/32, (dr>=0).float(),
                            1/(1+dr.clamp(min=0))*(dr>=0), (dr==0).float()),1)
        global_=torch.cat((radius/32,1/radius,(radius==1).float(),(radius<=3).float(),
                           g[:,8:9],(g[:,8:9]<0).float(),distance),1)
        # 12 oriented + 2 dimensions + 3 local projections + 14 common + 1 previous flag.
        rel=torch.cat((oriented,width,diag,along.abs(),
                       global_[:,None,:].expand(-1,8,-1),
                       prev.abs().sum(1)[:,None,None].expand(-1,8,-1)/2),2)
        summary=torch.cat((site_embed,(g[:,9:10]==1)[:,None,:].expand(-1,8,-1),
                           (g[:,10:11]==1)[:,None,:].expand(-1,8,-1),
                           (dr>=0).all(1)[:,None,None].expand(-1,8,-1)),2)
        head=torch.cat((near,pool,local,rim,rel,summary),2)
        scores=self.fuse(head).reshape(n,16)
        return scores[:,self.pairs].mean(2)
