"""First exit probabilities of the contracted forest in a hypothesized lattice."""
from collections import deque
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve


def graph(n, a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    return coo_matrix((np.ones(2*len(a)), (np.r_[a,b], np.r_[b,a])), shape=(n,n)).tocsr()


def currents(n, a, b, source, target):
    """Mass for each individual door leaving source, including parallel doors."""
    g = graph(n, a, b)
    _, labels = connected_components(g, directed=False)
    if source == target or labels[source] != labels[target]:
        return None
    active = np.flatnonzero((labels == labels[source]) & (np.arange(n) != target))
    lap = diags(np.asarray(g.sum(1)).reshape(-1)) - g
    rhs = (active == source).astype(float)
    volt = np.zeros(n)
    volt[active] = spsolve(lap[active][:,active].tocsc(), rhs)
    mass = np.where(a == source, volt[a]-volt[b], np.where(b == source, volt[b]-volt[a], 0.))
    if abs(mass.sum() - 1.) > 1e-8 or mass.min(initial=0.) < -1e-8:
        raise ArithmeticError("source currents violate unit injection")
    return np.maximum(0., mass)


def candidate(cells, px, py, frame):
    h, w = cells.shape
    yy, xx = np.indices((h,w))
    nodes = ((xx % 2 == px) & (yy % 2 == py) &
             (xx >= frame) & (yy >= frame) & (xx < w-frame) & (yy < h-frame))
    if np.any(nodes & (cells == ord("#"))):
        return None
    doors = np.zeros((h,w), bool)
    doors[1:-1] |= nodes[:-2] & nodes[2:]
    doors[:,1:-1] |= nodes[:,:-2] & nodes[:,2:]
    opened = (cells != ord("#")) & (cells != ord("?"))
    if np.any(opened & ~(doors | nodes)):
        return None
    structural = (cells != ord("?")) & ~doors
    if structural.sum() < 9:
        return None
    return nodes, doors, int(structural.sum())


class Forest:
    def __init__(self, cells, nodes, doors, evidence, frame):
        self.shape = cells.shape
        h, w = cells.shape
        self.frame, self.evidence = frame, evidence
        self.hypothesized = (cells == ord("?"))
        index = np.full(h*w,-1,int)
        node_cells = np.flatnonzero(nodes)
        index[node_cells] = np.arange(len(node_cells))
        door = np.flatnonzero(doors & (cells != ord("#")))
        horizontal = np.zeros(h*w, bool)
        horizontal.reshape(h,w)[:,1:-1] = nodes[:,:-2] & nodes[:,2:]
        offset = np.where(horizontal[door], 1, w)
        a, b = door-offset, door+offset
        fixed = cells.ravel()[door] != ord("?")
        ncomp, labels = connected_components(graph(len(node_cells), index[a[fixed]], index[b[fixed]]), directed=False)
        self.cyclic = int(fixed.sum()) != len(node_cells)-ncomp
        self.labels = np.full(h*w,-1,int)
        self.labels[node_cells] = labels
        self.labels[door[fixed]] = labels[index[a[fixed]]]
        self.open = self.labels.reshape(h,w) >= 0
        possible = ~fixed & (self.labels[a] != self.labels[b])
        self.a, self.b, self.door = a[possible], b[possible], door[possible]
        ca, cb = self.labels[self.a], self.labels[self.b]
        self.ncomp = ncomp
        self.edge_a, self.edge_b = ca, cb
        self.connected = connected_components(graph(ncomp,ca,cb),directed=False,return_labels=False)==1
        self._currents = lru_cache(maxsize=24)(self._get_currents)

    def _get_currents(self, source, target):
        return currents(self.ncomp, self.edge_a, self.edge_b, source, target)

    def inside(self, pos):
        h, w = self.shape
        distance = {pos: 0}
        first = {}
        todo = deque([pos])
        while todo:
            p = todo.popleft()
            y, x = divmod(p,w)
            for action, (nx,ny) in enumerate(((x,y-1),(x+1,y),(x,y+1),(x-1,y))):
                q = ny*w+nx
                if 0 <= nx < w and 0 <= ny < h and self.open[ny,nx] and q not in distance:
                    first[q] = action if p == pos else first[p]
                    distance[q] = distance[p]+1
                    todo.append(q)
        return distance, first

    def proposal(self, pos, target, uniform, measured):
        h, w = self.shape
        sc, tc = self.labels[[pos,target]]
        if sc < 0 or tc < 0 or pos == target:
            return None
        distance, first = self.inside(pos)
        if sc == tc:
            if measured is not None and distance[target] != measured:
                return None
            return first[target], 1., 1., distance[target], True
        masses = self._currents(sc, tc)
        if masses is None:
            return None
        entries = []
        ty, tx = divmod(target,w)
        for i in np.flatnonzero(masses > 1e-10):
            anchor, opposite = (self.a[i],self.b[i]) if sc == self.edge_a[i] else (self.b[i],self.a[i])
            if anchor not in distance:
                continue
            oy, ox = divmod(int(opposite),w)
            prefix = distance[anchor]
            if measured is not None and prefix+2+max(abs(ox-tx),abs(oy-ty)) > measured:
                continue
            if anchor == pos:
                # Entering an unknown door immediately would contradict the observed 3x3.
                continue
            entries.append((i, first[anchor], prefix, float(masses[i])))
        if not entries:
            return None
        total = sum(v[3] for v in entries)
        def rank(v):
            return ((0. if uniform else np.log(v[3])) - .07*v[2], -int(self.door[v[0]]))
        i, action, prefix, mass = max(entries, key=rank)
        probability = 1./len(entries) if uniform else mass/total
        return action, probability, mass, prefix, False


def layout(memory, goal):
    cells = np.frombuffer("".join(memory).encode("ascii"),np.uint8).reshape(len(memory),-1).copy()
    cells.ravel()[goal] = ord("B")
    options = []
    for py in (0,1):
        for px in (0,1):
            for frame in (0,1):
                fit = candidate(cells,px,py,frame)
                if fit is not None:
                    options.append((py,px,frame,fit))
    phases = {(py,px) for py,px,_,_ in options}
    if len(phases) != 1:
        return None, "ambiguous_phase" if phases else "incompatible_phase"
    if len(options) != 1:
        return None, "ambiguous_frame"
    _,_,frame,(nodes,doors,evidence) = options[0]
    forest = Forest(cells, nodes, doors, evidence, frame)
    if forest.cyclic:
        return None, "cycle"
    if not forest.connected:
        return None, "disconnected"
    return forest, "tree"
