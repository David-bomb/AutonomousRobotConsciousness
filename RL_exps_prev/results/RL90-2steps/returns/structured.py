"""Low-dimensional counterfactual return head on two learned sensor gradients."""
from functools import lru_cache
import json
import sys

from scorer import HERE, MOVES, CAUT, GEO, base, departure, destination, np, torch, viable
sys.path.insert(0,str(HERE/"spatial"))
from spatial_model import SensorImage

@lru_cache(maxsize=2)
def spatial(hard=False):
    return SensorImage(HERE/"spatial"/("spatial-hard.pt" if hard else "spatial.pt"))

@lru_cache(maxsize=640)
def gradients(v,hist,hard=False):
    legal=np.asarray([destination(v.window,(1,1),m) is not None for m in MOVES])
    ds=np.asarray([v.fuel_distance,v.repair_distance])
    p=spatial(hard).gradients(v,hist)
    raw=CAUT.evidence(v,hist)
    possible=(raw[:,:,1]>0)&legal[:,None]
    certain=(raw[:,:,0]>0)&legal[:,None]
    for t in (0,1):
        if ds[t]==0:
            p[:,t]=0
        elif possible[:,t].any():
            p[~possible[:,t],t]=0
            if possible[:,t].sum()==1:
                p[possible[:,t],t]=1
            p[certain[:,t],t]=1
    return p,certain,legal

@lru_cache(maxsize=640)
def bands(v,hist,hard=False):
    p,certain,legal=gradients(v,hist,hard)
    ds=np.asarray([v.fuel_distance,v.repair_distance])
    stocks=np.asarray([v.fuel,2*v.health])
    margins=stocks-ds
    action=GEO.XY
    last=np.asarray(v.last_move.value if v.moved else (0,0))
    cols=[]
    for t in (0,1):
        d=ds[t]
        slack=margins[t]
        other=1-t
        urgent=1./(1.+np.exp(np.clip((slack-margins[other])/4,-20,20)))
        active=(d>0)*(stocks[t]<95)
        phase=float(stocks[other]>=85)
        likelihood=p[:,t]
        for gate in (1./(1+max(0,slack)/6), urgent/(1+max(0,slack)/8),
                     float(slack<=2), float(slack<=6),float(0<=slack<=10)*phase,
                     urgent*float(slack<=8)*phase):
            cols.append(active*gate*likelihood)
        # Convincing prediction that an action descends, separated from weak support.
        gate=active*urgent/(1+max(0,slack)/5)
        cols.append(gate*(certain[:,t]))
        cols.append(gate*np.maximum(0,likelihood-.72)*3.57)
    cols.append((p[:,0]*p[:,1]) * (min(stocks)<60))
    cols.append(((action==last).all(1))*.3)
    cols.append(((action==-last).all(1))*.3)
    return np.stack(cols,1).astype(np.float32),legal

@lru_cache(maxsize=640)
def itinerary_bands(v,hist,hard=False):
    p,certain,legal=gradients(v,hist,hard)
    ds=np.asarray([v.fuel_distance,v.repair_distance])
    stocks=np.asarray([v.fuel,2*v.health-1])
    other=ds[::-1]
    # Detour to service t, come back along that route, then reach the other service.
    direct=(ds<=stocks)&(ds<stocks[::-1])
    guaranteed=(2*ds+other<=stocks[::-1])&direct
    must_be_first=other>stocks
    # At a service, prioritizing it again contributes zero action evidence.
    active=(ds>0)&(stocks<95)
    urgent=active & (must_be_first | (guaranteed&~guaranteed[::-1]))
    x,_=bands(v,hist,hard)
    x=x.copy()
    extra=[]
    for t in (0,1):
        u=1-t
        if urgent[u]:
            x[:,8*t:8*t+8] *= .10
        active_t=float(active[t])
        alt_margin=stocks[u]-2*ds[t]-ds[u]
        own_margin=stocks[t]-ds[t]
        for z in (urgent[t],must_be_first[t],guaranteed[t] and not guaranteed[u],
                  urgent[t] and ds[t]<=6,ds[t]<=2 and guaranteed[t],
                  (ds[t]>0)*max(0,1-abs(alt_margin)/10)*float(own_margin<=8)):
            extra.append(active_t*float(z)*p[:,t])
        extra.append(active_t*urgent[t]*certain[:,t])
    return np.column_stack([x,*extra]).astype(np.float32), legal

@lru_cache(maxsize=640)
def mission_bands(v,hist,hard=False):
    x,legal=itinerary_bands(v,hist,hard)
    p,certain,_=gradients(v,hist,hard)
    _,_,older,_=CAUT.base_parts(base().early,v,hist)
    ds=np.asarray([v.fuel_distance,v.repair_distance])
    stocks=np.asarray([v.fuel,2*v.health-1])
    direct=(ds<=stocks)&(ds<stocks[::-1])
    guaranteed=(2*ds+ds[::-1]<=stocks[::-1])&direct
    must=ds[::-1]>stocks
    max_time=stocks-ds
    pos=v.position
    reverse=np.zeros(8)
    if v.moved:
        back=tuple(-d for d in v.last_move.value)
        reverse=np.asarray([m.value==back for m in MOVES],float)
    fresh=np.zeros(8)
    for a in np.flatnonzero(legal):
        m=MOVES[a].value
        q=(pos[0]+m[0],pos[1]+m[1])
        fresh[a]=any("?" in row[max(0,q[0]-1):q[0]+2] for row in v.memory[max(0,q[1]-1):q[1]+2])
    extra=[]
    for t in (0,1):
        u=1-t
        pressured=float(ds[t]>0 and stocks[t]<95)
        preference=float(must[t] or (guaranteed[t] and not guaranteed[u]))
        if must[u] or (guaranteed[u] and not guaranteed[t]):
            pressure=0.05
        else:
            pressure=1./(1+max(0,max_time[t])/6.)
        old=older[:,t,0]
        consensus=np.sqrt(p[:,t]*old)
        for a in (consensus*pressure,consensus*preference,
                  old*pressure,old*preference,(p[:,t]-old)*pressure):
            extra.append(pressured*a)
        # Returning toward a service can defer another one on the current branch.
        other_route=float(guaranteed[u] and ds[u]>0 and ds[u]<=8)
        extra.append(pressured*reverse*p[:,t]*other_route)
        extra.append(pressured*reverse*p[:,t]*(max_time[t]<=1))
    extra.extend([fresh,reverse*fresh,reverse*(1-fresh)])
    return np.column_stack([x,*extra]).astype(np.float32),legal

def prepare(cfg):
    fname,_,mode=cfg.partition("@")
    pack=json.loads((HERE/fname).read_bytes())
    mode,_,rev=mode.partition("+")
    threshold=float(pack["threshold"] if not mode or mode=="safe" else mode)
    return np.asarray(pack["weights"],np.float32),threshold,mode=="safe",pack.get("hard",False),float(rev or 0)

@lru_cache(maxsize=48)
def head(cfg):
    weights,threshold,safe,hard,reverse_penalty=prepare(cfg)
    def score(v,hist,own):
        possible=viable(v,hist)
        if safe and possible[own]:
            q=np.zeros(8)
            q[own]=1.
            return q
        extractor={19:bands,33:itinerary_bands,50:mission_bands}[len(weights)]
        x,legal=extractor(v,hist,hard)
        scores=x@weights
        scores[own]+=threshold
        if reverse_penalty and v.moved and possible[own]:
            back=tuple(-z for z in v.last_move.value)
            reverse=next(i for i,m in enumerate(MOVES) if m.value==back)
            if reverse!=own and min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)>1:
                scores[reverse]-=reverse_penalty
        scores[~legal]=-1e9
        if (possible&legal).any():
            scores[~possible]=-1e9
        return scores
    return score

@lru_cache(maxsize=48)
def make_override(cfg):
    score=head(cfg)
    return lambda v,hist,own: int(score(v,hist,own).argmax())

class Policy:
    def __init__(self,cfg,score_factory=head):
        self.score=score_factory(cfg)
        self.departure=departure()
    def decide(self,v,hist=(None,None)):
        scores=self.departure.decide(v,hist)
        if scores is not None:
            return scores
        b=base()
        b.previous=hist
        own=MOVES.index(b.choose(v))
        return self.score(v,hist,own)
