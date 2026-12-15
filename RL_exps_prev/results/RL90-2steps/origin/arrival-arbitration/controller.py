"""Choose only among the three registered real actions using a current observation."""
import json
from pathlib import Path
if __package__:
    from .sources import HERE,MOVES,np,active,choices,q9
    from .features import describe
    from .origin import additions
else:
    from sources import HERE,MOVES,np,active,choices,q9
    from features import describe
    from origin import additions

SIMPLE=("majority","stock","stump","stump-wide","origin-vote")
LEARNED=("compact-safe","compact","ridge-safe","ridge","blend","blend-safe","origin-safe","origin")
HOW=SIMPLE+LEARNED

def values(model,vec,who):
    x=np.asarray(vec);scaled=np.clip((x-model["center"])/model["scale"],-3,3)
    compact=np.dot(model["compact"],np.r_[1.,scaled[model["keep"]]])
    ridge=np.dot(model["ridge"],np.r_[1.,scaled])
    rules=[z for z in model["rules"] if z["who"]==who and z["sign"]*x[z["index"]]>=z["sign"]*z["cut"]]
    threshold=max([z["gain"] for z in rules]+[0])
    directional=next((z["gain"] for z in model["bins"] if z["who"]==who and z["lo"]<=x[0]<z["hi"]),0)
    extra=np.asarray(additions(x,model["keys"],model["origin"]))
    norm=np.clip((extra-model["origin_mu"])/model["origin_sd"],-3,3)
    inferred=np.dot(model["origin_coef"],np.r_[1.,scaled[model["keep"]],norm])
    return {"majority":float(all(who))-.5,"stock":directional-.015,"stump":threshold-.045,
        "stump-wide":threshold-.008,"compact-safe":compact-.15,"compact":compact-.045,
        "ridge-safe":ridge-.15,"ridge":ridge-.045,"blend":.55*compact+.45*ridge+.3*directional-.045,
        "blend-safe":.55*compact+.45*ridge+.3*directional-.13,
        "origin-vote":extra[2]-.72 if extra[1]>.38 else -1.,
        "origin-safe":inferred-.14,"origin":inferred-.04}

def deviations(model,v,pair,qs):
    votes=[int(q.argmax()) for q in qs];result={}
    for a in sorted(set(votes)-{votes[0]}):
        keys,vec=describe(v,pair,qs,a)
        assert keys==model["keys"]
        result[a]=values(model,vec,[a==votes[1],a==votes[2]])
    return result

def action(mode,reference,alternatives):
    best=reference;gain=0.
    for a,proposals in alternatives.items():
        if proposals[mode]>gain:
            best=a;gain=proposals[mode]
    return best

class Controller:
    def __init__(self,model,mode):
        self.model,self.mode=model,mode
        self.reset()
    def reset(self):
        self.previous=(None,None)
    def scores(self,v,previous=None):
        if previous is None:
            previous=self.previous if v.last_move is not None else (None,None)
            self.previous=v.fuel_distance,v.repair_distance
        if not active(v):
            return q9(v,previous)
        qs=choices(v,previous);q=qs[0];own=int(q.argmax())
        alt=action(self.mode,own,deviations(self.model,v,previous,qs))
        if alt==own:return q
        out=q.copy();out[alt]=out[own]+max(1.,abs(out[own])*.01)
        return out
    def choose(self,v):
        return MOVES[int(self.scores(v).argmax())]

def load(weights=None,mode=None):
    if weights is None:weights=(HERE/"weights.json").read_bytes()
    if isinstance(weights,Path):weights=weights.read_bytes()
    config=json.loads(weights) if isinstance(weights,(bytes,str)) else weights
    selected=mode or config["mode"]
    if selected not in HOW:raise ValueError(selected)
    return Controller(config["model"],selected)
