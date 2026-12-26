"""Look ahead under the frozen incumbent only while the next ordinary view is determined."""
from dataclasses import replace
from functools import lru_cache
if __package__:
    from .public_runtime import np,MOVES,wave
    from .certified import bounds
    from .route_policy import region
    from .option_actor import prediction
else:
    from public_runtime import np,MOVES,wave
    from certified import bounds
    from route_policy import region
    from option_actor import prediction

@lru_cache(12000)
def next_view(v,h,a,payment):
    z=bounds(v,h);dx,dy=MOVES[a].value;x,y=v.position[0]+dx,v.position[1]+dy
    if not z[a,0]:return None,False
    if (v.dx,v.dy)==(dx,dy):return None,True
    tile=v.memory[y][x];nf=100 if tile=='F' else v.fuel-1;nh=100 if tile=='R' else v.health-payment
    if min(nf,nh)<=0:return None,False
    w=len(v.memory[0]);height=len(v.memory)
    window=tuple(''.join(v.memory[j][i] if 0<=j<height and 0<=i<w else '#' for i in range(x-1,x+2)) for j in range(y-1,y+2))
    if any('?' in s for s in window):return None,True
    if v.moved and v.last_move and v.last_move.value==(-dx,-dy) and None not in h:df,dr=h
    else:
        d=[]
        for j,current in [(0,v.fuel_distance),(1,v.repair_distance)]:
            lower=max(current-1,z[a,8+j]);upper=min(current+1,z[a,10+j]);
            if lower!=upper:return None,True
            d.append(lower)
        df,dr=d
    return replace(v,window=window,position=(x,y),dx=v.dx-dx,dy=v.dy-dy,fuel_distance=df,repair_distance=dr,fuel=nf,health=nh,last_move=MOVES[a],moved=True),True

@lru_cache(20000)
def fails(v,h,a,paid,depth,col):
    z=bounds(v,h)
    if not z[a,col]:return True
    if depth<=0:return False
    nv,viable=next_view(v,h,a,paid)
    if nv is None:return not viable
    pair=v.fuel_distance,v.repair_distance;b=int(wave().scores(nv,pair).argmax())
    return fails(nv,pair,b,1-paid,depth-1,col)

MENU={}
for name,k,col in [('strict4',4,1),('strict12',12,1),('strict24',24,1),('soft4',8,4),('soft8',12,5)]:
    MENU['look-'+name]=dict(type='look',depth=k,col=col)

def action(v,h,b,c):
    if min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)>12 or region(v) is None:return b
    z=bounds(v,h);legal=z[:,0].astype(bool)
    if legal.sum()<2 or not z[:,1].any():return b
    k,col=c['depth'],c['col'];fails_base=fails(v,h,b,0,k,col) and fails(v,h,b,1,k,col)
    if not fails_base:return b
    alt=[a for a in range(8) if a!=b and z[a,1] and not (fails(v,h,a,0,k,col) and fails(v,h,a,1,k,col))]
    if not alt:return b
    if len(alt)==1:return alt[0]
    t=prediction(v,h,b,'teacher-head.pt');q=prediction(v,h,b,'hybrid-head.pt');rank=.36*t[:,0]+.29*t[:,1]+.35*q[:,0]
    return max(alt,key=lambda a:rank[a])
