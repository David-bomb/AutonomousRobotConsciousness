"""Change wave4 only if its action cannot reach either the exit or a required service."""
if __package__:
    from .service_runtime import np,legal
    from .contact import phase,proof_positions
    from .feasible import masks
    from .options import geo,directions
else:
    from shared import np,legal
    from contact import phase,proof_positions
    from feasible import masks
    from options import geo,directions

def action(model,v,h,own):
    if v.fuel-v.fuel_distance>=2 and 2*v.health-v.repair_distance>=2:return own
    available=legal(v)
    if not available[own] or available.sum()<2:return own
    first=phase(v)
    if not first:return own
    if model.get("require_proof") and v.position not in proof_positions(v.memory,first):return own
    risks=[]
    for label,d,stock in (("R",v.fuel_distance,v.fuel),("F",v.repair_distance,2*v.health)):
        if stock-d>=2:continue
        mask,z=masks(v,h,label);available&=mask;risks.append((label,d,stock,z))
    if available[own] or not available.any():return own
    if available.sum()==1:return int(available.argmax())
    q=np.zeros(8)
    must_exit=any(d>stock for _,d,stock,_ in risks)
    if must_exit:
        if model.get("goal_model"):
            if __package__:from .service_goal import outputs
            else:from service_goal import outputs
            scores,_=outputs(v,h,model["goal_model"]);q+=scores[:,0]+.25*scores[:,1]
        else:
            g=geo(v,first);q+=.4*g[:,8]+.35*g[:,10]+.25*g[:,12]
    else:
        for label,d,stock,z in risks:
            if model.get("linear"):
                if __package__:from .sign_more import fields
                else:from sign_more import fields
                x,*_=fields(v,h,label);q+=x@np.asarray(model["linear"],np.float32)
            else:q+=directions(v,h,label)[0][:,0]
    return int(np.where(available,q,-1.e9).argmax())
