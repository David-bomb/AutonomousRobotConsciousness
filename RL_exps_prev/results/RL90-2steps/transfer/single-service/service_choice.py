"""An outcome-trained choice of an exit or second-service action after first fuel."""
if __package__:
    from .service_runtime import np
    from .contact import phase
    from .options import geo,select as expert_action
else:
    from shared import np
    from contact import phase
    from options import geo,select as expert_action

def route_context(v):
    g=geo(v,"F");l=g[:,0]>.5
    lower=-g[l,4].max()+1;weighted=-g[l,5].max()+1
    stock=min(v.fuel,2*v.health-1)
    return [2*v.health-1-v.repair_distance,stock-lower,weighted-v.repair_distance,
            v.repair_distance,v.health,v.fuel,weighted-lower]

def action(model,v,h,own):
    k=phase(v)
    if k and model.get("require_proof"):
        if __package__:from .contact import proof_positions
        else:from contact import proof_positions
        if v.position not in proof_positions(v.memory,k):return own
    if k=="R" and model.get("repair"):
        if model["repair"]["type"]=="proof":
            if __package__:from .proof_policy import action as prove
            else:from proof_policy import action as prove
            return prove(model["repair"],v,h,own)
        if __package__:from .sign import select
        else:from sign import select
        return select(model["repair"],v,h,own)
    if k!="F" or not model["rules"]:return own
    z=route_context(v)
    for r in model["rules"]:
        if not all(a<=z[i]<=b for i,a,b in r["bounds"]):continue
        name=r["expert"]
        if name in ("seek","exit","hybrid","excursion"):return expert_action(name,v,h,own)
        if name.startswith("svc-goal"):
            if __package__:from .service_goal import action as goal,preset
            else:from service_goal import action as goal,preset
            return goal(preset(name),v,h,own)
        if __package__:from .renewal import action as renew
        else:from renewal import action as renew
        return renew(name,v,h,own)
    return own
