"""Политика E-0094. Единственный вход для выбора команды — BlindView."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from maze.interface import Move

MOVES = tuple(Move)
SIDE = 64
SYMBOLS = "?#.ABFR"
CODES = np.zeros(256, dtype=np.uint8)
for index, character in enumerate(SYMBOLS, start=1):
    CODES[ord(character)] = index
EYE = np.eye(7, dtype=np.float32)


def encode(view):
    h, w = len(view.memory), len(view.memory[0])
    if max(h,w) > SIDE:
        raise ValueError("Карта превышает холст")
    raw = np.frombuffer("".join(view.memory).encode("ascii"), dtype=np.uint8)
    cells = CODES[raw].reshape(h,w)
    x,y = view.position
    geometry = (x,y,x+view.dx,y+view.dy,w,h)
    local = np.zeros(83, np.float32)
    local[:4] = x/max(1,w-1), y/max(1,h-1), view.dx/max(1,w-1), view.dy/max(1,h-1)
    for i, size in enumerate((view.fuel_distance, view.repair_distance)):
        if size is not None:
            local[4+2*i:6+2*i] = (np.log1p(size)/np.log1p(w*h), 1.)
    window = np.frombuffer("".join(view.window).encode("ascii"), dtype=np.uint8)
    local[8:71] = EYE[CODES[window]-1].ravel()
    local[71+(8 if view.last_move is None else MOVES.index(view.last_move))] = 1.
    local[80+(2 if view.moved is None else int(view.moved))] = 1.
    return cells, geometry, local


def batch(observations, device):
    grids = np.zeros((len(observations),SIDE,SIDE), dtype=np.uint8)
    for i,(cells,_,_) in enumerate(observations):
        h,w = cells.shape
        grids[i,:h,:w] = cells
    geometry = np.array([s[1] for s in observations], dtype=np.int64)
    local = np.stack([s[2] for s in observations])
    return tuple(torch.from_numpy(a).to(device) for a in (grids,geometry,local))


class Navigator(nn.Module):
    def __init__(self, encoder="cnn"):
        super().__init__()
        self.encoder = encoder
        if encoder == "cnn":
            self.layers = nn.ModuleList([nn.Conv2d(a,b,3,padding=d,dilation=d)
                                         for a,b,d in [(9,16,1),(16,24,2),(24,32,4)]])
            channels = 32
        elif encoder == "pool":
            self.layers = nn.ModuleList()
            channels = 9
        else:
            raise ValueError(encoder)
        self.head = nn.Sequential(nn.Linear(channels*17 + 83,128), nn.ReLU(), nn.Linear(128,8))
        self.register_buffer("axis",torch.arange(SIDE),persistent=False)
        self.register_buffer("types",torch.arange(1,8),persistent=False)
        self.register_buffer("bins",torch.arange(4),persistent=False)

    def forward(self, grids, geometry, local):
        x,y,gx,gy,w,h = geometry.unbind(1)
        cols = self.axis[None,:]
        rows = self.axis[None,:]
        mask = ((rows < h[:,None])[:,:,None] & (cols < w[:,None])[:,None,:])[:,None]
        agent = (rows == y[:,None])[:,:,None] & (cols == x[:,None])[:,None,:]
        goal = (rows == gy[:,None])[:,:,None] & (cols == gx[:,None])[:,None,:]
        types = grids[:,None] == self.types[None,:,None,None]
        features = torch.cat((types,agent[:,None],goal[:,None]),dim=1).float() * mask
        for layer in self.layers:
            features = F.relu(layer(features)) * mask
        # Средние считаются внутри настоящих размеров поля с сохранением 16 областей.
        def regions(length):
            labels = (4*self.axis[None,:]) // length[:,None]
            valid = self.axis[None,:] < length[:,None]
            weights = ((labels[:,None,:] == self.bins[None,:,None]) & valid[:,None,:]).float()
            return weights / weights.sum(-1, keepdim=True).clamp(min=1)
        pooled = regions(h)[:,None] @ features @ regions(w).transpose(1,2)[:,None]
        at_agent = features[torch.arange(len(x),device=x.device),:,y,x]
        return self.head(torch.cat((pooled.flatten(1),at_agent,local),dim=1))


def load_policy(weights):
    snapshot = torch.load(weights,map_location="cpu",weights_only=True)
    net = Navigator(snapshot["encoder"])
    net.load_state_dict(snapshot["state"])
    net.eval()
    def choose(view):
        scores = net(*batch([encode(view)],"cpu"))
        return MOVES[int(scores.argmax(1).item())]
    return choose

