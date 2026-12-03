"""Candidate walls and hairpins inferred solely from observed cell types."""
from functools import lru_cache

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def shifted_flanks(mask):
    upper = np.zeros_like(mask)
    lower = np.zeros_like(mask)
    upper[1:] = mask[:-1]
    lower[:-1] = mask[1:]
    return upper,lower


def evidence(walls,roads):
    wall_run = ndimage.minimum_filter1d(walls.astype(np.uint8),3,axis=1,mode="constant").astype(bool)
    road_run = ndimage.minimum_filter1d(roads.astype(np.uint8),3,axis=1,mode="constant").astype(bool)
    ru,rl = shifted_flanks(roads)
    wu,wl = shifted_flanks(walls)
    barrier = wall_run & (ru | rl)
    lane = road_run & wu & wl
    barrier[[0,-1]] = False
    barrier[:,[0,-1]] = False
    both = barrier & ru & rl
    return barrier,lane,both


def detect(cells):
    walls = cells==ord("#")
    roads = (cells!=ord("?")) & ~walls
    scores = []
    for transpose in (False,True):
        w,r = (walls.T,roads.T) if transpose else (walls,roads)
        b,l,both = evidence(w,r)
        bulk = ndimage.minimum_filter(r.astype(np.uint8),size=(2,2),mode="constant").sum()
        scores.append((float(b.sum()+both.sum()),float(l.sum()),int(bulk),b,l))
    candidates = []
    for orientation,(nb,nl,bulk,b,l) in enumerate(scores):
        ob,ol = scores[1-orientation][:2]
        if nb>=2 and bulk>=2 and nb>=1.8*(ob+1):
            strength = min(1.,nb/9.) * min(1.,nb/(2*(ob+1)))
            candidates.append((strength,"barrier",bool(orientation),b))
        if nl>=2 and nl>=1.8*(ol+1):
            strength = min(1.,nl/6.) * min(1.,nl/(2*(ol+1)))
            candidates.append((strength,"lane",bool(orientation),l))
    if not candidates:
        return None
    return max(candidates,key=lambda x:x[0])


def wall_world(cells, evidence_mask, version):
    road = cells!=ord("#")
    width = cells.shape[1]
    quantiles = (.12,.38,.62,.88)
    for i,y in enumerate(np.flatnonzero(evidence_mask.any(axis=1))):
        unknown = np.flatnonzero(cells[y]==ord("?"))
        if not len(unknown):
            continue
        road[y,unknown] = False
        # A visible gate stays open. Distinct worlds also allow an unseen gate.
        fraction = quantiles[(version+i)%4]
        gate = unknown[round(fraction*(len(unknown)-1))]
        road[y,max(0,gate-1):min(width,gate+2)] = True
        if version>=2 and len(unknown)>9:
            second = unknown[round((1-fraction)*(len(unknown)-1))]
            road[y,second] = True
    return road


def lane_world(cells, evidence_mask, version):
    h,w = cells.shape
    roads = (cells!=ord("?")) & (cells!=ord("#"))
    beacons = np.isin(cells,[ord("F"),ord("R"),ord("B"),ord("A")])
    count = evidence_mask.sum(axis=1)
    support = (count>0) | (beacons.sum(axis=1)>=2)
    order = np.argsort(-(count.astype(float)*2+beacons.sum(axis=1)),kind="stable")
    rows = []
    for y in order[support[order]]:
        if all(abs(y-k)>=2 for k in rows):
            rows.append(int(y))
    if not rows:
        return cells!=ord("#")
    # A distant beacon can mark another long road, without fixing its connector.
    for y in np.flatnonzero(beacons.any(axis=1)):
        if all(abs(y-k)>=3 for k in rows):
            rows.append(int(y))
    stride = 3 + version//2
    for y in range(min(rows)-stride,-1,-stride):
        rows.append(y)
    for y in range(max(rows)+stride,h,stride):
        rows.append(y)
    anchored = sorted(rows)
    for a,b in zip(anchored,anchored[1:]):
        segments = max(1,round((b-a)/stride))
        rows.extend(round(a+(b-a)*t/segments) for t in range(1,segments))
    rows = sorted(set(rows))
    open_model = np.zeros_like(roads)
    for y in rows:
        open_model[y,:] = True
    for i,(a,b) in enumerate(zip(rows,rows[1:])):
        span = max(2,round(w*.31))
        left = (i+version)%2==0
        xs = np.arange(min(w,span)) if left else np.arange(max(w-span,0),w)
        edge = (.06 if version<2 else .16)*(w-1)
        target = edge if left else (w-1-edge)
        blocked = (cells[a:b+1,xs]==ord("#")).sum(axis=0)
        known = roads[a:b+1,xs].sum(axis=0)
        scores = 20*blocked - 2*known + np.abs(xs-target)
        connector = xs[np.argmin(scores)]
        open_model[a:b+1,connector] = True
    return open_model


def distance_fields(open_model,cells,goal,edges):
    h,w = cells.shape
    start,end,s1,s2 = edges(h,w)
    opened = open_model.ravel()
    allow = opened[start] & opened[end] & opened[s1] & opened[s2]
    graph = csr_matrix((np.ones(int(allow.sum()),np.uint8),(start[allow],end[allow])),
                       shape=(h*w,h*w))
    sources = ([goal],np.flatnonzero(cells.ravel()==ord("F")),np.flatnonzero(cells.ravel()==ord("R")))
    result = []
    for sites in sources:
        if len(sites):
            distances = dijkstra(graph,indices=sites,min_only=True,unweighted=True)
        else:
            distances = np.full(h*w,np.inf)
        result.append(distances.astype(np.float32))
    return np.stack(result)


def worlds(memory,goal,edges):
    h,w = len(memory),len(memory[0])
    cells = np.frombuffer("".join(memory).encode("ascii"),np.uint8).reshape(h,w).copy()
    cells.ravel()[goal] = ord("B")
    picked = detect(cells)
    if picked is None:
        return None
    strength,style,transpose,mask = picked
    oriented = cells.T if transpose else cells
    proposed = []
    for version in range(4):
        layout = (wall_world(oriented,mask,version) if style=="barrier"
                  else lane_world(oriented,mask,version))
        layout[oriented==ord("#")] = False
        layout[(oriented!=ord("?")) & (oriented!=ord("#"))] = True
        proposed.append(distance_fields(layout.T if transpose else layout,cells,goal,edges))
    return strength,style,np.stack(proposed)

