"""Canonical representation of the frozen local observation network."""
from functools import lru_cache
if __package__:
    from .service_runtime import np,torch
    from .options import sensor
else:
    from shared import np,torch
    from options import sensor
from spatial_model import lib,sites,WIDTH

@lru_cache(maxsize=1500)
@torch.inference_mode()
def embedding(v,h,k):
    direction=int(k=="F");w=len(v.memory[0]);x,y=v.position;p=y*w+x
    goal=p+w*v.dy+v.dx
    ids=sites(v.memory,goal)
    now=np.array([v.fuel_distance,v.repair_distance],np.int32)
    prev=np.array([-1 if z is None else z for z in h],np.int32)
    dx,dy=v.last_move.value if v.moved else (0,0)
    inp=np.empty((1,WIDTH),np.uint8);perm=np.empty(8,np.int32)
    lib.spatial_input("".join(v.memory).encode(),w,len(v.memory),p,ids,now,prev,dx,dy,v.fuel,v.health,direction,inp,perm)
    net=sensor().net
    raw=torch.from_numpy(inp)
    patch=net.embedding(raw[:,:625].long().reshape(-1,25,25)).permute(0,3,1,2)
    geo=net.geometry((raw[:,625:].float()-100)/net.scales)
    rep=net.net[:-1](torch.cat((net.conv(patch),geo),1))
    return rep[0].numpy().copy(),perm

def residual(model,v,h,k):
    emb,perm=embedding(v,h,k)
    z=(emb-np.asarray(model["center"]))@np.asarray(model["basis"])
    return (z@np.asarray(model["head"])+np.asarray(model["bias"]))[perm]
