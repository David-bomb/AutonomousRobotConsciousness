from pathlib import Path
import sys
import numpy as np
from torch import nn
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'results/E-0018'),str(ROOT)]
from policy import BlindView

def static_features(v):
    if type(v) is not BlindView:raise TypeError("expected BlindView")
    h=len(v.memory);w=len(v.memory[0]);px,py=v.position
    goal=np.array([px+v.dx,py+v.dy])
    cells=np.frombuffer("".join(v.memory).encode("ascii"),np.uint8).reshape(h,w)
    sets=[np.argwhere(cells==ord(k))[:,::-1] for k in "FR"]
    diag=max(w,h);feat=[np.log1p(diag)/5,min(w,h)/diag]
    for pts in sets+[np.concatenate(sets)]:
        feat.extend([not len(pts),np.log1p(len(pts))/4])
        if len(pts):
            delta=np.abs(pts-goal)/diag
            radial=delta.max(1);manhattan=delta.sum(1)
            pair=np.max(np.abs(pts[:,None]-pts[None,:]),2)/diag
            geometric=np.sort(np.abs(pts.mean(0)-goal)/diag)
            eig=np.linalg.eigvalsh((pts-pts.mean(0)).T@(pts-pts.mean(0))/len(pts))/diag**2
            border=np.minimum(pts,np.array([w-1,h-1])-pts).min(1)/diag
            feat.extend([*np.quantile(radial,[0,.25,.5,.75,1]),radial.mean(),manhattan.mean(),
                         *np.quantile(pair,[.5,.9,1]),*geometric,*eig,border.mean(),
                         *(np.bincount((pts[:,0]%2)*2+(pts[:,1]%2),minlength=4)/len(pts)).tolist()])
        else:feat.extend([0.]*19)
    if all(len(p) for p in sets):
        distances=np.max(np.abs(sets[0][:,None]-sets[1][None,:]),2)/diag
        feat.extend([distances.min(),distances.mean(),distances.max(),distances.min(0).mean(),distances.min(1).mean()])
    else:feat.extend([0.]*5)
    return np.array(feat,np.float32)


class Selector(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,4))
    def forward(self,x):return self.net(x)


