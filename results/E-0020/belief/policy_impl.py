"""Stateless route inference using current service lengths and visible road structure."""
from functools import lru_cache

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn

from policy import BlindView, MOVES, OFFSETS, edges


class Network(nn.Module):
    def __init__(self, mode=0):
        super().__init__()
        self.register_buffer("mode", torch.tensor(mode))
        self.head = nn.Sequential(nn.Linear(18, 24), nn.Tanh(), nn.Linear(24, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, prior):
        return (prior+self.head(x).squeeze(-1)).amax(-1)


def terrain(cells, goal):
    # Lines of known cells distinguish a continuous barrier or causeway from
    # a heap of independent walls. Only quantities derived from this snapshot enter.
    h, w = cells.shape
    observed = (cells==ord(".")) | (cells==ord("B")) | (cells==ord("#"))
    open_cell = observed & (cells!=ord("#"))
    marked = (cells==ord("F")) | (cells==ord("R"))
    marked.ravel()[goal] = True
    support = observed.astype(float) + .4*marked
    hits = open_cell.astype(float) + .4*marked
    mean = (hits.sum()+1)/(support.sum()+2)
    alternatives, errors = [], []
    for axis, span in ((0, h), (1, w)):
        num = ndimage.uniform_filter1d(hits, size=min(span,15), axis=axis, mode="constant")*min(span,15)
        den = ndimage.uniform_filter1d(support, size=min(span,15), axis=axis, mode="constant")*min(span,15)
        rowmean = (hits.sum(axis=axis, keepdims=True)+2*mean)/(support.sum(axis=axis,keepdims=True)+2)
        alternatives.append((num+2*rowmean+mean)/(den+3))
        # Leave-one-out likelihood selects which axis is predictive.
        n = hits.sum(axis=axis,keepdims=True)-hits
        d = support.sum(axis=axis,keepdims=True)-support
        p = (n+2*mean)/(d+2)
        errors.append(float(np.sum(np.where(open_cell,-np.log(p),-np.log1p(-p))*observed)))
    scores = -.25*(np.array(errors)-min(errors))
    weight = np.exp(scores)
    p = sum(a*v for a,v in zip(alternatives,weight))/weight.sum()
    # Common road lattices may have a parity class occupied almost entirely by walls.
    parity = np.indices((h,w))
    idx = (parity[0]%2)*2+(parity[1]%2)
    n = np.bincount(idx.ravel(),weights=hits.ravel(),minlength=4)
    d = np.bincount(idx.ravel(),weights=support.ravel(),minlength=4)
    odds = (n+2*mean)/(d+2)
    factor = np.clip(odds[idx]/mean, .15, 2.0)
    p = np.clip(p*factor,.04,.97)
    return p.ravel()


def prepare(view, mode):
    if type(view) is not BlindView:
        raise TypeError("expected BlindView")
    h, w = len(view.memory), len(view.memory[0])
    cells = np.frombuffer("".join(view.memory).encode("ascii"), dtype=np.uint8)
    img = cells.reshape(h,w)
    x,y = view.position
    pos = y*w+x
    goal = (y+view.dy)*w+(x+view.dx)
    group = [np.array([goal]),np.flatnonzero(cells==ord("F")),np.flatnonzero(cells==ord("R"))]
    sites = np.concatenate(group)
    kind = np.repeat(np.arange(3),[len(g) for g in group])
    readings = (None,view.fuel_distance,view.repair_distance)
    left,right,side1,side2 = edges(h,w)
    free = cells != ord("#")
    permitted = free[left]&free[right]&free[side1]&free[side2]
    left,right,side1,side2 = (a[permitted] for a in (left,right,side1,side2))
    diagonal = (left!=side1)&(left!=side2)
    unknown = cells==ord("?")
    structural = np.ones(len(cells))
    if mode & 1:
        p = terrain(img,goal)
        structural = .07 + 1.9 * (1-p)**1.5
    extra = unknown*structural
    edge_risk = np.maximum.reduce([extra[i] for i in (left,right,side1,side2)])
    unknown_edge = edge_risk>0
    known = ~unknown_edge
    shape = (len(cells),len(cells))
    def graph(mask, weight):
        return csr_matrix((weight,(left[mask],right[mask])),shape=shape)
    all_edges = np.ones(left.size,dtype=bool)
    certain = graph(known,np.ones(known.sum()))
    observed = dijkstra(certain,indices=sites,unweighted=True)
    risk = edge_risk * (1.+.65*diagonal)
    levels = (.4,1.3,3.8,9.) if mode & 2 else (1.3,)
    best = None
    for value in levels:
        mat = graph(all_edges,1.+value*risk)
        trial = dijkstra(mat,indices=pos)
        error = .002*abs(np.log(value/1.3))
        for k in (1,2):
            if readings[k] is not None and group[k].size and readings[k] > 0:
                est = trial[group[k]].min()
                error += abs(np.log((est+1)/(readings[k]+1)))
        if best is None or error < best[0]:
            best = (error,mat,value)
    dist = np.minimum(dijkstra(best[1],indices=sites),1e4)
    proof_graph_mask = (left != pos) & (right != pos)
    proof_graph = graph(proof_graph_mask,np.ones(proof_graph_mask.sum()))
    # Computing optimistic lengths is local mathematical inference, with the
    # actual position removed as a vertex. There are no calls to the simulator.
    lb = [None] + [dijkstra(proof_graph,indices=sites0,unweighted=True,min_only=True)
                   if len(sites0) else None for sites0 in group[1:]]
    footprint = np.ones((3,3),np.uint8)
    unseen = ndimage.convolve(unknown.reshape(h,w).astype(np.uint8),footprint,mode="constant")
    centers = (free & ~unknown).reshape(h,w) & (unseen==0)
    previous = pos
    if view.last_move is not None and view.moved:
        dx,dy = view.last_move.value
        previous -= dy*w+dx
    seen = np.zeros(3)
    for k in (1,2):
        g = group[k]
        if readings[k] is None or len(g)==0:
            seen[k] = 1.
            continue
        closed_sites = centers.ravel()[g]
        if closed_sites.any() or previous in g or pos in g:
            distance_back = dist[np.where(kind==k)[0][closed_sites],pos].min(initial=1e4)
            # A very distant earlier stop may warrant going to another station.
            seen[k] = 1. if min(distance_back,0. if pos in g or previous in g else 1e4) < 70*k else .65
    first,second = np.asarray([(0,0)]+[(i,0) for i in range(1,len(sites))]+
        [(i,j) for i in range(1,len(sites)) for j in range(1,len(sites)) if kind[i]!=kind[j]]).T
    available = np.array([True,readings[1] is not None,readings[2] is not None])
    keep = ((first==0) | (sites[first]!=pos)) & available[kind[first]] & available[kind[second]]
    first,second = first[keep],second[keep]
    k1,k2 = kind[first],kind[second]
    lengths = dist[first,pos].copy()
    for k in (1,2):
        if readings[k] is not None:
            lengths[k1==k] = np.maximum(lengths[k1==k],readings[k])
    mid = dist[first,sites[second]]
    total = lengths+mid+dist[second,goal]
    delay1 = np.where(k1==1,lengths,np.where(k2==1,lengths+mid,total))
    delay2 = np.where(k1==2,lengths,np.where(k2==2,lengths+mid,total))
    cost = total+1.6*((1-seen[1])*delay1 + (1-seen[2])*delay2)
    cost -= cost.min()
    valid = [i for i,(dx,dy) in enumerate(OFFSETS)
             if "#" not in (view.window[1+dy][1+dx],view.window[1][1+dx],view.window[1+dy][1])]
    ff = np.zeros((8,3,18),np.float32)
    prior = np.full((8,3),-1e4,np.float32)
    if not valid:
        prior[0,0] = 0.
        return ff,prior
    dest = pos+OFFSETS[valid,0]+w*OFFSETS[valid,1]
    onward = dist[first[:,None],dest]
    penalties = np.zeros_like(onward)
    for k in (1,2):
        d = readings[k]
        if d is None or d == 0:
            continue
        exact = (k1==k) & (observed[first,pos]==d)
        onward[exact] = np.minimum(observed[first[exact,None],dest],1e4)
        near = (k1==k) & (dist[first,pos] <= dist[kind==k,pos].min()+.01)
        penalties[near] = (lb[k][dest] >= d)*1.8
    gaps = np.minimum(onward-onward.min(axis=1,keepdims=True),8.)
    scores = -.19*cost[:,None] - 2.35*gaps - penalties
    for aidx,a in enumerate(valid):
        dx,dy = OFFSETS[a]
        nx,ny = x+dx,y+dy
        explore = unseen[ny,nx]/5.
        back = dest[aidx]==previous
        same = view.last_move is MOVES[a] and view.moved
        for k in (0,1,2):
            options = np.flatnonzero(k1==k)
            if not len(options):
                continue
            i = options[np.argmax(scores[options,aidx])]
            prior[a,k] = scores[i,aidx] - .24*back + .065*bool(same) + .10*explore
            ff[a,k] = (k==0,k==1,k==2,k2[i]!=0,seen[1],seen[2],
                       min(3.,cost[i]/10),min(3.,(total[i]-dist[0,pos])/12),
                       min(3.,delay1[i]/20),min(3.,delay2[i]/20),
                       min(3.,lengths[i]/16),gaps[i,aidx]/2,back,explore,
                       bool(same),penalties[i,aidx],np.log1p(best[2]),float(best[0]<.16))
    return ff,prior


class Encoder:
    def __init__(self, mode):
        self.encode = lru_cache(maxsize=256)(lambda v:prepare(v,mode))


class Policy:
    def __init__(self, net, **kwargs):
        self.net = net
        self.encoder = Encoder(int(net.mode.item()))

    @torch.no_grad()
    def __call__(self, view):
        x,p = self.encoder.encode(view)
        return MOVES[int(self.net(torch.from_numpy(x),torch.from_numpy(p)).argmax())]


def load_policy(weights_path):
    model = Network()
    model.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(model.eval())
