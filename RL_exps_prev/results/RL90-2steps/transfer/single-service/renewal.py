"""Direct escape or paid fuel excursion conditional on a visible first service."""
if __package__:
    from .service_runtime import np
    from .options import geo,directions
    from .contact import phase
else:
    from shared import np
    from options import geo,directions
    from contact import phase

def action(expert,v,h,own):
    k=phase(v)
    if not k:return own
    g=geo(v,k);l=g[:,0]>.5
    if l.sum()<2:return own
    def highest(q):
        z=q.copy();z[own]+=.08
        return int(np.where(l,z,-1.e8).argmax())
    stock=min(v.fuel,2*v.health-1)
    goal_known=-g[l,1].max()
    if goal_known<=stock:return highest(g[:,1])
    stock_other=v.fuel if k=="R" else 2*v.health
    other=v.fuel_distance if k=="R" else v.repair_distance
    lower=-g[l,4].max()+1
    weighted=-g[l,5].max()+1
    emergency=stock_other<other and lower<=stock+1
    if emergency:
        return highest(.4*g[:,8]+.35*g[:,10]+.25*g[:,12])
    if k=="R" or expert=="svc-emergency":return own
    home=-g[l,2].max();gain=100-v.fuel-home;gap=v.fuel-home
    if expert in ("svc-return","svc-all","svc-return-wide"):
        threshold=10 if expert=="svc-return-wide" else 4
        if 0<=gap<=threshold and gain>=12 and 2*v.health-1>=home+min(lower,other)+5:
            return highest(g[:,2])
    if expert in ("svc-direct","svc-all"):
        if weighted+5<=stock and weighted+3<=other and weighted-lower<=8:
            return highest(.45*g[:,8]+.35*g[:,10]+.2*g[:,12])
    return own
