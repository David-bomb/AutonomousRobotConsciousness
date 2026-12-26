"""Public road features and exact swept cells for straight physical segments."""
from functools import lru_cache

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn

from policy import OFFSETS

CELL_DIM = 17
EDGE_DIM = 18


@lru_cache(maxsize=24)
def template(h, w):
    yy, xx = np.indices((h,w))
    pieces = []
    for length in (1, 3, 6):
        for action, (dx, dy) in enumerate(OFFSETS):
            ex, ey = xx + length*dx, yy + length*dy
            fit = (ex >= 0) & (ex < w) & (ey >= 0) & (ey < h)
            x, y = xx[fit], yy[fit]
            if not len(x):
                continue
            start = y*w+x
            cells, centres = [], []
            for j in range(1, length+1):
                q = start+j*(dx+w*dy)
                centres.append(q)
                cells.append(q)
                if dx and dy:
                    cells += [q-dx, q-w*dy]
            def pad(parts, width):
                out = np.full((len(x), width), h*w, np.int32)
                out[:, :len(parts)] = np.stack(parts,axis=1)
                return out
            def exterior(x, y):
                return np.where((x>=0)&(x<w)&(y>=0)&(y<h),y*w+x,h*w)
            end = centres[-1]
            pieces.append((start,end,np.full(len(x),action),np.full(len(x),length),
                           pad(cells,18),pad(centres,6),exterior(x-dx,y-dy),
                           exterior(x+(length+1)*dx,y+(length+1)*dy)))
    if not pieces:
        return None
    return tuple(np.concatenate(group).astype(np.int32) for group in zip(*pieces))


def road_features(view):
    h,w=len(view.memory),len(view.memory[0])
    x,y=view.position
    bx,by=x+view.dx,y+view.dy
    cell=np.frombuffer("".join(view.memory).encode("ascii"),np.uint8).reshape(h,w).copy()
    cell[by,bx]=ord("B")
    unknown=cell==ord("?")
    wall=cell==ord("#")
    road=~(wall|unknown)
    seen=~unknown
    yy,xx=np.indices((h,w))
    def density(axis):
        return (1+road.sum(axis,keepdims=True))/(2+seen.sum(axis,keepdims=True))
    def proximity(mask):
        if not mask.any():
            return np.zeros((h,w))
        return 1/(1+ndimage.distance_transform_cdt(~mask,metric="chessboard"))
    def smooth(a,n):
        return ndimage.uniform_filter(a.astype(np.float32),size=n,mode="constant")
    site=(cell==ord("F"))|(cell==ord("R"))
    anchor=site.copy()
    anchor[by,bx]=True
    roads=np.pad(road,1,constant_values=False)
    arms=sum(roads[1+dy:1+dy+h,1+dx:1+dx+w].astype(np.int8)
             for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)))
    intersection=road&(arms>=3)
    central=1-np.maximum(abs(2*xx-(w-1))/max(1,w-1),abs(2*yy-(h-1))/max(1,h-1))
    cols=[density(0),density(1),smooth(road,3),smooth(wall,3),smooth(road,7),smooth(wall,7),
          proximity(road),proximity(wall),proximity(anchor),proximity(intersection),
          anchor.any(0)[None,:],anchor.any(1)[:,None],xx==bx,yy==by,central,
          np.minimum(np.minimum(xx,w-1-xx),np.minimum(yy,h-1-yy))/max(1,min(w,h)/2),
          np.full((h,w),road.sum()/max(1,seen.sum()))]
    features=np.stack(np.broadcast_arrays(*cols),-1).reshape(-1,CELL_DIM).astype(np.float32)
    return cell, np.vstack([features,np.zeros((1,CELL_DIM),np.float32)])


def graph(view, rng=None):
    h,w=len(view.memory),len(view.memory[0])
    fixed=template(h,w)
    if fixed is None:
        return None
    cell,features=road_features(view)
    raw=np.r_[cell.ravel(),np.uint8(0)]
    s,e,a,length,required,centres,back,ahead=fixed
    wall=raw==ord("#")
    unknown=raw==ord("?")
    road=(~(unknown|wall))&(raw!=0)
    okay=(~wall[s]) & (~wall[required].any(1))
    ids=np.flatnonzero(okay)
    if rng is not None:
        uncertain=unknown[required].any(1)
        groups=[np.flatnonzero(okay & uncertain & (length==n)) for n in (1,3,6)]
        ids=np.concatenate([rng.choice(g,min(16,len(g)),replace=False) for g in groups])
    s,e,a,length,required,centres,back,ahead=(v[ids] for v in fixed)
    need=unknown[required]
    k=need.sum(1)
    diagonal=(OFFSETS[a,0]*OFFSETS[a,1])!=0
    support=road[back]|road[ahead]
    required_size=length*(1+2*diagonal)
    cols=[length/6,diagonal,OFFSETS[a,0]==0,OFFSETS[a,1]==0,
          k/18,k/required_size,road[s],road[e],road[back],road[ahead],
          wall[back],wall[ahead],
          features[s,8],features[e,8],features[s,9],features[e,9],
          (features[s,14]+features[e,14])/2,features[s,16]]
    ctx=np.stack(cols,-1).astype(np.float32)
    return features,s,e,a,length,required,centres,need,ctx,support


class Probabilities(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell=nn.Sequential(nn.Linear(CELL_DIM,24),nn.ReLU(),nn.Linear(24,1))
        self.segment=nn.Sequential(nn.Linear(EDGE_DIM+2,24),nn.ReLU(),nn.Linear(24,1))

    def joint(self,ctx,total,count):
        extra=torch.stack((total.clamp(min=-40)/8,total/count.clamp(min=1)),dim=-1)
        return self.segment(torch.cat((ctx,extra.detach()),dim=-1)).squeeze(-1)


@torch.inference_mode()
def route(view,target,base,model,mode):
    g=graph(view)
    if g is None:
        return base,np.zeros(5,np.float32)
    ft,s,e,a,length,required,centres,need,ctx,support=g
    w=len(view.memory[0])
    x,y=view.position
    origin=y*w+x
    if mode=="uniform":
        total=-np.log(2)*need.sum(1)
    else:
        logp=torch.nn.functional.logsigmoid(model.cell(torch.from_numpy(ft)).squeeze(-1)).numpy()
        total=(logp[required]*need).sum(1)
    if mode=="joint":
        ids=np.flatnonzero((length>1)&need.any(1))
        if len(ids):
            z=model.joint(torch.from_numpy(ctx[ids]),torch.from_numpy(total[ids]),
                          torch.from_numpy(need[ids].sum(1)))
            total[ids]=torch.nn.functional.logsigmoid(z).numpy()
    cost=length-3*total
    inward=(s!=origin)&~(centres==origin).any(1)
    graph_t=csr_matrix((cost[inward],(e[inward],s[inward])),shape=(len(ft)-1,len(ft)-1))
    distances=dijkstra(graph_t,indices=target,directed=True)
    first=s==origin
    costs=np.full(8,np.inf)
    np.minimum.at(costs,a[first],cost[first]+distances[e[first]])
    best=int(np.argmin(costs))
    if not np.isfinite(costs[best]) or costs[base]<=costs[best]+1e-5:
        return base,np.zeros(5,np.float32)
    gap=min(12.,costs[base]-costs[best])
    source_features=np.array([1.,gap/3.,min(1.,costs[best]/40.),
        sum(row.count("?") for row in view.memory)/(len(ft)-1),
        float(target==(y+view.dy)*w+x+view.dx)],np.float32)
    return best,source_features
