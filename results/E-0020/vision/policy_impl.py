"""A physical action head on the local and global permitted map, with a frozen route prior."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from policy import MOVES, BlindView
from route_base import Network as RouteNetwork, RouteEncoder


SYMBOLS = np.array([{"?":1,"#":2,".":3,"A":3,"F":4,"R":5,"B":6}.get(chr(i),0)
                    for i in range(256)],dtype=np.uint8)


def image_at(board, x, y, extent, scale):
    offset = np.arange(-extent,extent+1)
    xx = x+np.rint(offset*scale).astype(int)
    yy = y+np.rint(offset*scale).astype(int)
    h,w = board.shape
    valid_x = (xx>=0)&(xx<w)
    valid_y = (yy>=0)&(yy<h)
    result = np.zeros((2*extent+1,2*extent+1),np.uint8)
    result[np.ix_(valid_y,valid_x)] = board[np.ix_(yy[valid_y],xx[valid_x])]
    return result


class Encoder:
    def __init__(self):
        self.route = RouteEncoder()
        self.encode = lru_cache(maxsize=128)(self._encode)

    def _encode(self, view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        x,y = view.position
        h,w = len(view.memory),len(view.memory[0])
        board = SYMBOLS[np.frombuffer("".join(view.memory).encode("ascii"),dtype=np.uint8)].reshape(h,w)
        board[y+view.dy,x+view.dx]=6
        local = image_at(board,x,y,12,1.)
        scale = max(1., max(x,w-1-x,y,h-1-y)/16.)
        global_grid = image_at(board,x,y,16,scale)
        for marker in (4,5,6):
            yy,xx=np.where(board==marker)
            global_grid[16+np.rint((yy-y)/scale).astype(int),16+np.rint((xx-x)/scale).astype(int)] = marker
        previous = view.last_move.value if view.last_move is not None else (0,0)
        scalar = np.array([view.dx/max(w,h),view.dy/max(w,h),
            np.log1p(view.fuel_distance or 0)/5,np.log1p(view.repair_distance or 0)/5,
            view.fuel_distance is not None,view.repair_distance is not None,*previous,
            bool(view.moved),view.last_move is not None,np.log1p(w)/5,np.log1p(h)/5],np.float32)
        route,prior = self.route.encode(view)
        return local,global_grid,scalar,route,prior


def tower():
    return nn.Sequential(nn.Conv2d(7,16,3,padding=1),nn.ReLU(),
        nn.Conv2d(16,24,3,stride=2,padding=1),nn.ReLU(),
        nn.Conv2d(24,32,3,stride=2,padding=1),nn.ReLU(),
        nn.Conv2d(32,40,3,stride=2,padding=1),nn.ReLU(),
        nn.AdaptiveAvgPool2d((3,3)),nn.Flatten())


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = RouteNetwork().requires_grad_(False)
        self.local_tower = tower()
        self.global_tower = tower()
        self.context = nn.Sequential(nn.Linear(732,128),nn.ReLU())
        self.action = nn.Sequential(nn.Linear(128+45+3+8,80),nn.ReLU(),nn.Linear(80,4))
        self.service = nn.Linear(128,2)
        self.register_buffer("identity",torch.eye(8))
        with torch.no_grad():
            self.action[-1].weight[0].zero_()
            self.action[-1].bias[0].zero_()

    def forward(self,local,global_grid,scalars,route,prior):
        def image(t):
            return F.one_hot(t.long(),7).permute(0,3,1,2).float()
        ctx=self.context(torch.cat([self.local_tower(image(local)),self.global_tower(image(global_grid)),scalars],-1))
        rep = torch.cat([ctx[:,None,:].expand(-1,8,-1),route.flatten(2),prior.clamp(-12.,5.)/6.,
                         self.identity.unsqueeze(0).expand(ctx.shape[0],-1,-1)],-1)
        head = self.action(rep)
        base = self.base(route,prior)
        return base+head[:,:,0],head[:,:,1:].transpose(1,2),self.service(ctx)


def load_initial(weights_path):
    net=Network()
    net.base.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return net


class Policy:
    def __init__(self,net):
        self.net=net
        self.encoder=Encoder()

    @torch.no_grad()
    def __call__(self,view):
        data=[torch.from_numpy(a).unsqueeze(0) for a in self.encoder.encode(view)]
        return MOVES[int(self.net(*data)[0].argmax())]


def load_policy(weights_path):
    net=Network()
    net.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True))
    return Policy(net.eval())
