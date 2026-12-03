"""Learn a fixed local order for probing neighbors; a return edge identifies the next probe."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from global_atlas import HERE,parent
from composed import late_scores,correction
from policy import MOVES

COMPASS=(0,4,1,5,2,6,3,7)
VECTORS=np.array([m.value for m in MOVES],dtype=np.int16)
BACK=(2,3,0,1,6,7,4,5)


@lru_cache(512)
def sites(memory):
    return tuple(tuple((x,y) for y,r in enumerate(memory) for x,c in enumerate(r) if c==k) for k in "FR")


def features(position,sites2,goal,readings,open_cells,legal,k):
    x,y=position
    dest=[*sorted(sites2[k],key=lambda p:(max(abs(p[0]-x),abs(p[1]-y)),p)),
          *sorted(sites2[1-k],key=lambda p:(max(abs(p[0]-x),abs(p[1]-y)),p)),goal]
    delta=np.array(dest)-np.array(position)
    u=VECTORS[:,0,None];v=VECTORS[:,1,None]
    along=delta[None,:,0]*u+delta[None,:,1]*v
    lateral=delta[None,:,1]*u-delta[None,:,0]*v
    rows=[]
    for a in range(8):
        index=COMPASS.index(a)
        sign=1 if lateral[a,0]>=0 else -1
        order=[COMPASS[(index+sign*j)%8] for j in range(8)]
        core=[readings[k]/35,readings[1-k]/35,k,abs(int(u[a,0]*v[a,0])),x%2,y%2,
              max(abs(delta[0]))/35,max(abs(delta[1]))/35]
        rows.append([*open_cells[order],*legal[order],*(along[a]/45),*(sign*lateral[a]/45),*core])
    return np.asarray(rows,np.float32)


def local(window):
    open_cells=np.array([window[1+int(dy)][1+int(dx)]!="#" for dx,dy in VECTORS])
    legal=open_cells.copy()
    for a in range(4,8):
        dx,dy=VECTORS[a]
        legal[a]&=window[1][1+int(dx)]!="#" and window[1+int(dy)][1]!="#"
    return open_cells,legal


def network():
    return nn.Sequential(nn.Linear(34,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,3))


@lru_cache(1)
def trained():
    net=network()
    net.load_state_dict(torch.load(HERE/"rotor.pt",weights_only=True,map_location="cpu"))
    return net.eval().requires_grad_(False)


@lru_cache(4096)
@torch.inference_mode()
def ranked(position,landmarks,goal,readings,window,k):
    open_cells,legal=local(window)
    raw=features(position,landmarks,goal,readings,open_cells,legal,k)
    probs=trained()(torch.from_numpy(raw)).softmax(-1).numpy()
    expected=probs[:,0]-probs[:,2]
    return tuple(i for i in np.argsort(-expected,kind="stable") if legal[i])


def potential(p,readings,landmarks,k):
    closest=min(max(abs(q[0]-p[0]),abs(q[1]-p[1])) for q in landmarks[k])
    return readings[k],readings[1-k],closest,p[1],p[0]


def select(v,pair,k):
    landmarks=sites(v.memory)
    cur=v.position
    goal=cur[0]+v.dx,cur[1]+v.dy
    now=(v.fuel_distance,v.repair_distance)
    order=ranked(cur,landmarks,goal,now,v.window,k)
    if not v.moved or None in pair:
        return order[0],None,False
    dx,dy=v.last_move.value
    before=cur[0]-dx,cur[1]-dy
    back=BACK[MOVES.index(v.last_move)]
    assert back in order
    worsened=potential(cur,now,landmarks,k)>potential(before,pair,landmarks,k)
    return (back if worsened else order[(order.index(back)+1)%len(order)]),back,worsened


def options():
    return [(0,0)]+[(mode,slack) for slack in (2,7,20) for mode in range(1,5)]


def scores(v,pair,config):
    tail=late_scores(v,pair,1)
    if tail is not None:return correction().adjust(v,pair,tail,True),True
    q=parent().adjust(v,pair)
    mode,limit=config
    if not mode:return q,False
    free=(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
    k=int(free[1]<free[0])
    now=(v.fuel_distance,v.repair_distance)
    if min(free)>limit or now[k]==0:return q,False
    action,back,up=select(v,pair,k)
    base=int(q.argmax())
    if back is None:activate=mode==4
    else:
        # Below the full-navigation option, only intervene on a measured excursion
        # or a proposed reversal towards an already measured, more distant neighbor.
        reversal=(base==back and pair[k]>now[k])
        uphill=(up and now[k]>pair[k])
        activate=(mode==1 and reversal) or (mode==2 and uphill) or (mode==3 and (reversal or uphill)) or mode==4
    if activate and action!=base:
        q=q.copy();q[action]=q[base]+1.
    return q,False
