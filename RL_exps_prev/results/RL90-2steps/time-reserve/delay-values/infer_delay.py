"""Ordinary observation to corrected wave9 score vector. Only two readings survive between calls."""
import json,sys
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
try:
    from .public_input import inputs,MOVES
    from .value_model import ValueNet,torch,unpack,spatial,family,FAM,ROOT
except ImportError:
    from public_input import inputs,MOVES
    from value_model import ValueNet,torch,unpack,spatial,family,FAM,ROOT
HERE=Path(__file__).resolve().parent
# Weight of k0, maximum baseline probability, minimum alternative probability,
# minimum utility gain, maximum positive fuel slack (or unlimited), reverse gain factor.
CONFIGS={
    'certain':(1.,.36,.77,.40,200,1.),'shield':(.86,.55,.67,.27,200,1.),
    'risk':(.72,.71,.62,.19,200,1.),'ahead':(.43,.88,.62,.135,200,1.25),
    'curve':(.22,.98,.57,.10,200,1.4),'narrow':(.57,.91,.66,.145,14,1.25),
    'guarded':(.42,.96,.78,.215,200,1.5),'strong':(.70,.90,.76,.295,200,1.5),
    'broad':(.32,.994,.62,.065,200,1.22)}
@lru_cache(8)
def network(name):
    model=ValueNet();model.load_state_dict(torch.load(HERE/(name+'.pt'),map_location='cpu',weights_only=True)['state']);return model.eval().requires_grad_(False)
@lru_cache(4096)
@torch.inference_mode()
def image_features(image):
    s=spatial('cpu');x=torch.from_numpy(np.frombuffer(image,np.uint8).copy()).long().reshape(1,25,25);return s.conv(s.embedding(x).permute(0,3,1,2))
@lru_cache(2048)
@torch.inference_mode()
def geometry_features(geometry):
    s=spatial('cpu');x=torch.from_numpy(np.frombuffer(geometry,np.uint8).copy()).float().reshape(1,26);return s.geometry((x-100)/s.scales)
@lru_cache(6144)
@torch.inference_mode()
def branch_features(raw):
    s=spatial('cpu');z=s.net[:-1](torch.cat((image_features(raw[:625]),geometry_features(raw[625:])),1));return z,s.net[-1](z).reshape(1,8,3)
@lru_cache(4096)
@torch.inference_mode()
def encoded(v,h):
    raw,perm=inputs(v,h);z,p=branch_features(raw[:651].tobytes());rz,rp=branch_features(raw[879:1530].tobytes());t=torch.from_numpy(raw[None]);j=t[:,1530:1538].long()
    prior=torch.cat((p,rp.gather(1,j[:,:,None].expand(-1,-1,3))),-1);glob=torch.cat((t[:,651:687],t[:,1538:1603]),1);local=torch.cat((t[:,687:879].reshape(-1,8,24),t[:,1603:].reshape(-1,8,40)),2)
    return (torch.cat((z,rz),1),prior,glob,local),perm
@lru_cache(8192)
@torch.inference_mode()
def advice(name,v,h):
    xs,perm=encoded(v,h);z=network(name)(*xs)[0].sigmoid().numpy()[perm];p=z[:,0] if name.endswith('dense') else z.mean(1)
    # Integral emphasizes the short usable range, while retaining longer filters.
    area=z@np.array([0,.08,.12,.13,.13,.12,.11,.10,.09,.07,.05],np.float32)
    return p,area
@lru_cache(8192)
def eligible(v,h):
    allowed,cert,low=family().feasibility(v,h);return allowed,bool(cert)
def adjust(name,config,v,h,q):
    if name.startswith(('pair','ensemble')):
        try:from .pair_policy import decide
        except ImportError:from pair_policy import decide
        return decide(name,config,v,h,q)
    b=int(q.argmax());c=CONFIGS[config]
    if v.fuel-v.fuel_distance>c[4]:return b
    allowed,cert=eligible(v,h)
    if cert or allowed.sum()<1:return b
    p,area=advice(name,v,h);utility=c[0]*p+(1-c[0])*area
    a=int(np.where(allowed,utility,-2.).argmax())
    if a==b or p[b]>c[1] or p[a]<c[2]:return b
    factor=1.
    if v.moved and MOVES[a]==tuple(-k for k in v.last_move.value):factor=c[5]
    if utility[a]-utility[b]<c[3]*factor:return b
    return a
def scores(name,config,v,h,q):
    a=adjust(name,config,v,h,q);b=int(q.argmax())
    if a==b:return q
    r=q.copy();r[a]=q[b]+max(1.,abs(float(q[b]))*.01);return r
class Controller:
    def __init__(self,model,preset):self.model=model;self.config=preset;self.parent=family().wave();self.previous=(None,None)
    def scores(self,v):
        h=self.previous if v.last_move is not None else (None,None);self.previous=(v.fuel_distance,v.repair_distance);return scores(self.model,self.config,v,h,self.parent.scores(v,h))
def load(weights):
    c=json.loads(weights);raw=(HERE/'freeze.json').read_bytes();f=json.loads(raw);arm=c['arm']
    if sha256(raw).hexdigest()!=c.get('freeze') or arm not in f['entries']:raise ValueError('unregistered model selection')
    for n,sha in f['runtime'].items():
        if sha256((HERE/n).read_bytes()).hexdigest()!=sha:raise ValueError('different local asset '+n)
    if sha256((FAM/'seal.json').read_bytes()).hexdigest()!=f['family_seal']:raise ValueError('different family dependency')
    if sha256((ROOT/'results/RL90-2steps/directions/family-mandatory-test/first_refuel.py').read_bytes()).hexdigest()!=f['station_proof']:raise ValueError('different public service proof')
    return Controller(*f['entries'][arm])
