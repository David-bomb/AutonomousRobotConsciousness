"""Choose persistently between reachable exploration frontiers with a certified return."""
from functools import lru_cache
if __package__:
    from .public_runtime import np,fields
    from .route_policy import region
else:
    from public_runtime import np,fields
    from route_policy import region

MENU={}
for n,col,gap,only,known,w in [('near',1,100,1,.0,.10),('nearcritical',1,10,1,1,.05),('medium',2,36,1,1,.25),('far',4,100,1,1,.15),
                               ('farlate',4,14,1,1,.30),('fargoal',4,100,0,1,.28),('late',3,6,1,1,.08),('prior',4,19,1,0,.18)]:
    MENU['safe-'+n]=dict(type='safe',col=col,gap=gap,only=only,known=known,w=w)

@lru_cache(8192)
def options(v,known):
    x,s=fields(v,False)
    if not s[2] and not known:x,s=fields(v,True)
    return (x,s) if s[2] else (None,None)

def action(v,h,b,c):
    if min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)>c['gap']:return b
    reg=region(v)
    if reg is None or not reg[0]:return b
    x,s=options(v,c['known'])
    if x is None or c['only'] and not x[b,1:5].any():return b
    options_mask=x[:,c['col']]>0
    if options_mask[b] or not options_mask.any():return b
    # The first movement can serve several reachable frontiers or service routes.
    # Resolve ties by agreement with feasible resource-aware policies.
    guide=(x[:,1:5]@np.array([.22,.25,.30,.23]))+c['w']*(x[:,6]+x[:,8]+x[:,13]);return int(np.where(options_mask,guide,-10).argmax())
