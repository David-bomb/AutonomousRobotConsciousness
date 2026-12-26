"""Выбор физического хода с условием на конкретную точку на текущей карте."""
import numpy as np
import torch
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from torch import nn

from policy import BlindView, MOVES, OFFSETS, edges
from route_base import Network, RouteEncoder


N_FEATURES = 58


def task_geometry(view):
    if type(view) is not BlindView:
        raise TypeError("expected BlindView")
    h, w = len(view.memory), len(view.memory[0])
    cells = np.frombuffer("".join(view.memory).encode("ascii"), np.uint8)
    wall, unknown = cells == ord("#"), cells == ord("?")
    x, y = view.position
    pos = y*w+x
    goal = (y+view.dy)*w+x+view.dx
    groups = [[goal], np.flatnonzero(cells == ord("F")), np.flatnonzero(cells == ord("R"))]
    sites = np.concatenate(groups).astype(int)
    kinds = np.repeat([0, 1, 2], [len(g) for g in groups])
    offmask = np.array(["#" not in (view.window[1+dy][1+dx],view.window[1][1+dx],
                                    view.window[1+dy][1]) for dx, dy in OFFSETS])
    ids = np.flatnonzero(offmask)
    features = np.zeros((len(sites), 8, N_FEATURES), np.float32)
    prior = np.full((len(sites), 8), -10000., np.float32)
    if not len(ids):
        prior[:,0] = 0.
        return features, prior, sites, kinds
    dx, dy = OFFSETS[ids].T
    dest = (y+dy)*w+x+dx
    s, e, p, q = edges(h, w)
    allowed = ~(wall[s] | wall[e] | wall[p] | wall[q])
    s, e, p, q = (a[allowed] for a in (s, e, p, q))
    spec = unknown[s] | unknown[e] | unknown[p] | unknown[q]
    through = (s != pos) & (e != pos)
    diag = (s != p) & (s != q)
    wall_frac = wall.sum()/max(1,(~unknown).sum())
    weight = 1.+spec*(.32+wall_frac*(.85+1.4*diag))
    road = (~wall & ~unknown).reshape(h,w)
    seen = ~unknown.reshape(h,w)
    # Частота дороги в строке и столбце, со сглаживанием при малом числе открытых клеток.
    row = (1.+road.sum(1))/(2.+seen.sum(1))
    col = (1.+road.sum(0))/(2.+seen.sum(0))
    horizontal = (s//w == e//w)
    lane = np.where(horizontal, row[s//w], col[s%w])
    lane = np.where(diag, .45*np.minimum(row[s//w],col[s%w]), lane)
    terrain = 1. + spec * (.3+5.*(1.-lane)**2 + 1.5*diag)

    def field(mask, weights, unit=False):
        matrix = csr_matrix((weights[mask], (s[mask], e[mask])), shape=(h*w,h*w))
        return np.minimum(10000., dijkstra(matrix, indices=dest, unweighted=unit))

    unrestricted = field(np.ones(len(s),bool),weight)
    cut = field(through,weight)
    lower = field(through,weight,True)
    axial = field(through,terrain)
    known = field(through & ~spec,weight,True)
    estimates = [m[:,sites].T+1 for m in (unrestricted,cut,lower,axial,known)]
    est,blocked,low,lanes,upper = estimates
    def gap(a):
        return a - np.min(a,axis=1,keepdims=True)
    def scaled(a,cap=200):
        return np.log1p(np.minimum(a,cap))/5.

    prior[:,ids] = -2.4*np.minimum(4.,gap(est))
    cols = []
    for arr in estimates:
        cols += [np.clip(gap(arr),0,16)/4, scaled(arr), scaled(arr.min(1,keepdims=True)),
                 arr < 10000]
    cols += [np.minimum(80., np.maximum(0.,upper-low))/20,
             np.minimum(30., np.maximum(0.,blocked-est))/8,
             np.clip(lanes-blocked,-20,20)/8]
    sensors = [None,view.fuel_distance,view.repair_distance]
    for kind in (1,2):
        sel = kinds == kind
        r = sensors[kind]
        if sel.any() and r is not None:
            lg = low[sel].min(0)
            ug = upper[sel].min(0)
            cols += [r/80, lg <= r, ug == r, np.clip(lg-r,-20,20)/10,
                     np.clip(est[sel].min(0)-r,-20,20)/10]
        else:
            cols += [0.]*5
    tdx, tdy = (sites%w-x)[:,None], (sites//w-y)[:,None]
    direct = np.maximum(abs(tdx),abs(tdy))
    dot = (tdx*dx+tdy*dy)/np.maximum(1.,np.sqrt((tdx**2+tdy**2)*(dx**2+dy**2)))
    front = ndimage.maximum_filter(unknown.reshape(h,w),size=3,mode="constant").ravel()
    front &= ~unknown & ~wall
    reach = known < 10000
    frontier = reach & front
    fdist = np.min(np.where(frontier,known,10000.),axis=1)
    previous = view.last_move.value if view.last_move is not None else (0,0)
    reverse = bool(view.moved) & (dx == -previous[0]) & (dy == -previous[1])
    tkind = kinds[:,None]
    rd = np.array([sensors[k] if sensors[k] is not None else -1 for k in kinds])[:,None]
    cols += [tkind==0, tkind==1, tkind==2, scaled(direct), dot,
             (np.maximum(abs(tdx-dx),abs(tdy-dy))-direct),
             scaled(np.maximum(0.,est.min(1,keepdims=True)-direct)),
             np.abs(tdx)/w, np.abs(tdy)/h,
             dx*dy != 0, reverse, len(ids)/8, wall_frac, unknown.mean(),
             np.log1p(reach.sum(1))/6, np.log1p(frontier.sum(1))/5, scaled(fdist),
             row[y+dy], col[x+dx], row[sites//w,None], col[sites%w,None],
             low <= rd, upper == rd, (rd >= 0) & (est.min(1,keepdims=True) <= rd+1),
             scaled(np.abs(est-rd))]
    assert len(cols) == N_FEATURES
    features[:,ids] = np.stack(np.broadcast_arrays(*cols),axis=-1)
    return features, prior, sites, kinds


class PhysicalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.planner = Network()
        self.planner.requires_grad_(False)
        self.turn = nn.Sequential(nn.Linear(N_FEATURES,96),nn.ReLU(),nn.Linear(96,64),
                                  nn.ReLU(),nn.Linear(64,1))
        nn.init.zeros_(self.turn[-1].weight)
        nn.init.zeros_(self.turn[-1].bias)
        self.register_buffer("gain",torch.tensor(1.))

    def forward(self,x,base):
        return base + self.gain*self.turn(x).squeeze(-1)


class Policy:
    def __init__(self,net):
        self.net = net
        self.route = RouteEncoder()

    @torch.no_grad()
    def inputs(self,view,swap=False):
        features, prior, target_ids = self.route.encode(view)
        scores = torch.from_numpy(prior) + self.net.planner.adjust(torch.from_numpy(features)).squeeze(-1)
        a,k = np.unravel_index(scores.argmax().item(),scores.shape)
        target = int(target_ids[a,k])
        xx, pp, sites, kinds = task_geometry(view)
        source = target
        group = np.flatnonzero(kinds==k)
        if swap and k != 0 and len(group)>1:
            target = int(group[(int(np.flatnonzero(group==target)[0])+1)%len(group)])
        # Ограничение большой разности на допустимых ходах сохраняет исходный argmax.
        raw = scores[:,k].numpy()
        base = np.where(pp[target] < -999., -10000., np.maximum(-4.,raw-raw.max())).astype(np.float32)
        return xx[target],base,int(sites[source]),int(sites[target])

    @torch.no_grad()
    def __call__(self,view):
        x,base,_,_ = self.inputs(view)
        return MOVES[self.net(torch.from_numpy(x),torch.from_numpy(base)).argmax().item()]


def load_policy(weights_path):
    model = PhysicalNet()
    model.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(model.eval())
