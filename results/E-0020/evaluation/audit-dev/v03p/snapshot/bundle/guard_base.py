"""Политика G-v2 с проверкой допустимости отклонения от хода I02."""
import numpy as np
import torch
from direction_base import PhysicalNet, Policy
from policy import OFFSETS


class GuardedPolicy(Policy):
    def inputs(self,view,swap=False):
        x,base,original,target=super().inputs(view,swap)
        default=int(base.argmax())
        # Канал 7 — достижимость конкретной точки после хода без возврата в исходную клетку.
        feasible=(base>-999) & (x[:,7]>.5)
        px,py=view.position
        h,w=len(view.memory),len(view.memory[0])
        reveals=np.zeros(8,bool)
        for i,(dx,dy) in enumerate(OFFSETS):
            if feasible[i]:
                nx,ny=px+dx,py+dy
                reveals[i]=any("?" in row[max(0,nx-1):min(w,nx+2)]
                               for row in view.memory[max(0,ny-1):min(h,ny+2)])
        keep=feasible & (reveals | ~feasible[default])
        if feasible[default] or not keep.any():
            keep[default]=True
        return x,np.where(keep,base,-10000.).astype(np.float32),original,target


def load_policy(weights_path):
    net=PhysicalNet()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return GuardedPolicy(net.eval())
