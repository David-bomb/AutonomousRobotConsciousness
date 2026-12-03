import json
from pathlib import Path
if __package__:
    from .core import HERE,MOVES,np,indicators,q9,legal
    from .model import predict,neighbor_prediction
    from .neural import estimate
else:
    from core import HERE,MOVES,np,indicators,q9,legal
    from model import predict,neighbor_prediction
    from neural import estimate

# Name → (predictor, retained linear weight, cost of losing a previously successful run, gate).
CONFIG={
    "point-tight":("point",.65,1.30,.10),"point-mid":("point",.65,1.08,.055),
    "point-tree":("point",.20,1.05,.05),
    "augmented-tight":("augmented",.60,1.30,.10),"augmented-mid":("augmented",.60,1.08,.055),
    "augmented-tree":("augmented",.20,1.05,.05),
    "robust-tight":("robust",.60,1.30,.10),"robust-mid":("robust",.60,1.08,.055),
    "robust-tree":("robust",.20,1.05,.05),"robust-wide":("robust",.65,.92,.025),
    "local-tight":("local",.55,1.35,.09),"local-mid":("local",.55,1.08,.04),
    "critical-tight":("critical",.55,1.25,.10),"critical-mid":("critical",.50,1.05,.035),
    "state-native-tight":("state-native",.70,1.10,.13),"state-native-mid":("state-native",.70,1.,.055),
    "state-aug-tight":("state-aug",.85,1.10,.13),"state-aug-mid":("state-aug",.85,1.,.055),
    "state-robust-tight":("state-aug",.20,1.10,.13),"state-robust-mid":("state-aug",.20,1.,.055),
    "agreement":("combined",.55,1.15,.055),"neighbor-veto":("veto",.55,1.08,.06),
}

def proposals(v,model):
    keys,raw,own,votes=indicators(v);assert keys==model["keys"]
    estimates={}
    base_abs={k:estimate(raw[str(own)],keys,m) for k,m in model["absolute"].items()}
    for a,features in raw.items():
        if int(a)!=own:
            estimates[int(a)]={k:predict(features,keys,m) for k,m in model["models"].items()}
            if min(features[keys.index("fuel-slack")],features[keys.index("repair-slack")])>6:
                estimates[int(a)]["critical"]=np.zeros((2,2))
            estimates[int(a)]["local"]=neighbor_prediction(features,model["nearest"])
            for k,m in model["absolute"].items():
                delta=estimate(features,keys,m)-base_abs[k]
                estimates[int(a)][k]=np.column_stack((np.maximum(delta,0),np.maximum(-delta,0)))
    return own,votes,estimates

def decide(config,own,votes,estimates):
    name,mix,risk,gate=CONFIG[config]
    selected=own;best=gate
    for a,families in estimates.items():
        utility={}
        for family,outputs in families.items():
            win,loss=mix*outputs[0]+(1-mix)*outputs[1]
            utility[family]=float(win-risk*loss)
        if name=="combined":
            value=.45*utility["robust"]+.35*utility["augmented"]+.20*utility["point"]
            if min(utility.values())<-.05:continue
        elif name=="veto":
            value=utility["robust"]
            if min(utility["point"],utility["augmented"])<.01:continue
        else:value=utility[name]
        if value>best:
            selected=a;best=value
    return selected

class Controller:
    def __init__(self,pack,mode):
        self.model=pack;self.mode=mode;self.reset()
    def reset(self):self.previous=None,None
    def scores(self,v,previous=None):
        if previous is None:
            previous=self.previous if v.last_move is not None else (None,None)
            self.previous=v.fuel_distance,v.repair_distance
        q=q9(v,previous)
        if v.last_move is not None or len(legal(v))<2:return q
        own,votes,p=proposals(v,self.model)
        a=decide(self.mode,own,votes,p)
        if a==own:return q
        out=q.copy();out[a]=out[own]+max(1.,abs(out[own])*.01)
        return out
    def choose(self,v):return MOVES[int(self.scores(v).argmax())]

def load(weights=None,mode=None):
    if weights is None:weights=(HERE/"weights.json").read_bytes()
    if isinstance(weights,str) and not weights.lstrip().startswith("{"):weights=Path(weights)
    if isinstance(weights,Path):weights=weights.read_bytes()
    obj=json.loads(weights) if isinstance(weights,(str,bytes)) else weights
    name=mode or obj["mode"]
    if name not in CONFIG:raise ValueError(name)
    return Controller(obj["model"],name)
