"""Ранние оценки восьми ходов по памяти клеток и двум предыдущим дальностям."""
from importlib import import_module
from functools import lru_cache
from pathlib import Path
import os
import ctypes as ct
from dataclasses import replace
import sys
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
if 'DIPLOM_ROOT' in os.environ:
    ROOT = Path(os.environ['DIPLOM_ROOT']).resolve()
else:
    local_roots = [*HERE.parents, Path('C:/Users/David/University/Diplom')]
    ROOT = next((p for p in local_roots if (p / 'maze/interface.py').is_file()), None)
if ROOT is None or not (ROOT / 'maze/interface.py').is_file():
    raise FileNotFoundError('Set DIPLOM_ROOT to the Diplom directory containing maze/interface.py')
sys.path.insert(0, str(ROOT))
cp = import_module('results.E-0016.prev-two.cautious_policy')
geo = import_module('results.E-0016.policy')
MOVES = geo.MOVES
INCUMBENT = ROOT/'results/verification-rl80/wave3-conservative/model.pt'
RETRAINED = ROOT/'results/RL-2steps/conservative/model.pt'

@lru_cache(1)
def belief_library():
    lib=ct.CDLL(str(HERE/'beliefs.dll'))
    lib.beliefs.argtypes=[ct.c_char_p,*([ct.c_int]*4),cp.INTS,cp.INTS,cp.INTS,ct.c_int,np.ctypeslib.ndpointer(np.float32)]
    lib.beliefs.restype=None
    return lib

def beliefs(v,previous,draws):
    w=len(v.memory[0]); x,y=v.position; pos=y*w+x; old=pos
    if v.moved:
        dx,dy=v.last_move.value; old-=dx+w*dy
    curr=np.array([v.fuel_distance,v.repair_distance],np.int32)
    prev=np.array([-1 if z is None else z for z in previous],np.int32)
    out=np.empty((8,44),np.float32)
    belief_library().beliefs(''.join(v.memory).encode('ascii'),w,len(v.memory),pos,old,
                             cp.sites(v.memory,sites_for(v)),curr,prev,draws,out)
    return out

def sites_for(v):
    x,y = v.position
    return (x+v.dx,y+v.dy)

@lru_cache(2048)
def seen_services(memory):
    kinds=set()
    for y,row in enumerate(memory):
        for x,t in enumerate(row):
            if t in 'FR' and t not in kinds and all('?' not in r[x-1:x+2] for r in memory[y-1:y+2]):
                kinds.add(t)
    return tuple(t in kinds for t in 'FR')

@lru_cache(1024)
def lattice(memory):
    w,h=len(memory[0]),len(memory)
    return tuple(''.join('#' if c=='?' and (x in (0,w-1) or y in (0,h-1) or not(x%2 or y%2)) else c for x,c in enumerate(row)) for y,row in enumerate(memory))

def features(v,prev):
    goal=sites_for(v)
    sites,raw=geo.geometry(v.memory,v.position,goal)
    _,sparse=geo.geometry(lattice(v.memory),v.position,goal)
    # A dead-end move may have no known route to goal. Feasibility uses the local window.
    legal=np.asarray([geo.destination(v.window,(1,1),m) is not None for m in MOVES])
    xy=geo.XY; p=np.asarray(v.position); target=sites-p
    d=np.array([v.fuel_distance,v.repair_distance]); stock=np.array([v.fuel,2*v.health]); old=np.array([-1 if i is None else i for i in prev]); shift=np.where(old>=0,d-old,0)
    ev=cp.evidence(v,prev)
    vals=[np.broadcast_to(np.r_[d/40, stock/100, np.clip((stock-d)/10,-3,3), shift, old>=0, np.abs(target[0]).sum()/40],(8,11))]
    for k in (0,1):
        e=ev[:,k]; denom=np.maximum(e.max(0),1e-8)
        vals.extend([e/denom,np.log1p(e)/3])
    def encode_sites(indices):
        field=[]
        for index in indices:
            rel=target[index]; dxdy=xy@rel
            dist=0 if index==0 else d[(index-1)//2]
            fields=[np.tile([np.abs(rel).sum()/45,np.abs(rel).max()/40],(8,1)),(dxdy/max(1,np.abs(rel).sum()))[:,None]]
            for geometry in (raw,sparse):
                rr=geometry[:,3*index:3*index+3]
                fields.extend([np.minimum(rr,100)/50,np.minimum(rr-rr[legal].min(0),30)/10,np.clip(rr-dist,-30,30)/10,rr<=dist])
            field.append(np.concatenate(fields,axis=1))
        if len(indices)==1: return field[0]
        # Canonical station order based on observable distance estimates and relative offset.
        priority=[(sparse[legal,3*i+1].min(),abs(target[i]).sum(),abs(target[i]).max()) for i in indices]
        return np.concatenate([field[i] for i in sorted(range(len(indices)),key=priority.__getitem__)],axis=1)
    vals.extend([encode_sites([0]),encode_sites([1,2]),encode_sites([3,4])])
    for g in (raw,sparse):
        vals.extend([np.minimum(g[:,15:16],80)/20,np.log1p(g[:,16:17])/5,np.minimum(g[:,17:18],80)/20,g[:,18:19]])
    last=np.array(v.last_move.value if v.moved else (0,0))
    vals.append(np.stack([xy@last/2,(xy==last).all(1),(xy==-last).all(1),abs(xy).sum(1)-1,np.full(8,legal.sum()/8)],axis=1))
    x=np.concatenate(vals,axis=1).astype('f4'); x[~legal]=0
    return x,legal

class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.edge=nn.Sequential(nn.Linear(n,112),nn.LayerNorm(112),nn.SiLU(),nn.Linear(112,80),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(160,80),nn.SiLU(),nn.Linear(80,10))
    def forward(self,x,mask):
        h=self.edge(x); context=h.masked_fill(~mask[:,:,None],-1e4).amax(1,keepdim=True).expand_as(h)
        return self.head(torch.cat([h,context],dim=-1))

class Early:
    def __init__(self,weights=None):
        w=weights if isinstance(weights,dict) else torch.load(weights or HERE/'sensor.pt',map_location='cpu',weights_only=True)
        self.net=Net(w['n']); self.net.load_state_dict(w['state']); self.net.eval().requires_grad_(False)
        self.draws=w.get('draws',0)
        self.strategy=w.get('strategy')
        self.reset()
    def reset(self): self.previous=(None,None)
    @torch.inference_mode()
    def parts(self,view,previous,encoded=None):
        x,legal=features(view,previous) if encoded is None else encoded
        if self.draws:
            x=np.concatenate([x,beliefs(view,previous,self.draws)],axis=1)
        z=self.net(torch.from_numpy(x[None]),torch.from_numpy(legal[None]))[0]
        # Predicted optimal action and feasibility of finishing under period-two wear.
        prob=z[:,2:8].reshape(8,2,3).softmax(-1).numpy()
        gains=prob[:,:,0]-prob[:,:,2]
        possible=x[:,[12,44]]>.5; certain=x[:,[11,43]]>.5
        for k in (0,1):
            if possible[:,k].sum()==1: certain[:,k]|=possible[:,k]
        gains=np.where(certain,1.,np.where(possible,gains,np.minimum(gains,-.25)))
        q=(z[:,0]+1.2*torch.nn.functional.logsigmoid(z[:,1])).numpy()
        rel=(q-q[legal].max())/max(1.,q[legal].std())
        return q,np.maximum(rel,-5),gains,legal,z[:,1].sigmoid().numpy()

    @staticmethod
    def rank(view,parts,strategy):
        q,rel,gains,legal,_=parts
        if strategy is None: return np.where(legal,q,-1e6)
        slope,qweight,period,priority_bonus,goalweight=strategy
        distances=np.array([view.fuel_distance,view.repair_distance])
        budgets=np.array([view.fuel,period*view.health])
        margins=budgets-distances
        seen=seen_services(view.memory)
        margins=margins+priority_bonus*np.array(seen)
        margins=np.where(distances==0,1000.,margins)
        k=int(margins.argmin())
        relevant=gains[:,k]; other=gains[:,1-k]
        scale=1+float(abs(margins[0]-margins[1])<5)*.3
        score=slope*relevant+qweight*rel+goalweight*other/scale
        return np.where(legal,score,-1e6)

    def scores(self,view,previous=None):
        if previous is None:
            if view.last_move is None: self.reset()
            previous=self.previous; self.previous=(view.fuel_distance,view.repair_distance)
        return self.rank(view,self.parts(view,previous),self.strategy)
    def choose(self,view): return MOVES[int(self.scores(view).argmax())]

class Hybrid(Early):
    def __init__(self,weights=None):
        super().__init__(weights)
        pack=torch.load(weights or HERE/'sensor.pt',map_location='cpu',weights_only=True)
        self.hybrid=pack.get('hybrid',[1.,0,0.,0.,0.])
        self.anchor=cp.load(INCUMBENT.read_bytes())

    @torch.inference_mode()
    def anchor_scores(self,v,previous,period):
        return self.reference(self.anchor,v,previous,period)

    @staticmethod
    @torch.inference_mode()
    def reference(net,v,previous,period=1.):
        effective=replace(v,health=min(100,int(period*v.health+.5))) if period!=1 else v
        q,legal,_,_=cp.base_parts(net.early,effective,previous)
        own=int(q.argmax())
        _,slack=cp.urgency(effective)
        if legal.sum()>1 and 0<=slack<=2:
            _,best,delta=net.decision(effective,previous)
            if delta>net.threshold: q[best]=q[own]+1
        return (q-q[legal].max())/max(.5,q[legal].std())

    @staticmethod
    def hybrid_rank(v,parts,reference,parameters):
        period,mode,strength,threshold,dist_limit=parameters
        q,rel,gains,legal,survival=parts
        if mode==0: return reference
        tight=np.array([v.fuel-v.fuel_distance,2*v.health-v.repair_distance])
        done=seen_services(v.memory); dist=(v.fuel_distance,v.repair_distance)
        use=np.array([d>0 and (not seen or margin<4) for d,seen,margin in zip(dist,done,tight)])
        k=int(np.where(use,tight,1000).argmin())
        old=int(reference.argmax())
        if mode==1:  # targeted neural corrections under tight supplies
            if not use[k] or tight[k]>dist_limit: return reference
            proposal=gains[:,k]+.16*survival+.03*np.maximum(reference,-5)
        elif mode==2:  # predicted viability of the action on a complete period-two mission
            proposal=survival+.05*np.maximum(rel,-5)+.02*np.maximum(reference,-5)
        elif mode==3:  # combine the two estimates of action value
            return np.where(legal, reference+strength*np.maximum(rel,-4),-1e6)
        else:
            if not use[k] or tight[k]>dist_limit: return reference
            proposal=gains[:,k]+.38*survival+.10*rel
        advantage=proposal-proposal[old]
        proposed=np.where(legal,proposal,-1e6).argmax()
        if advantage[proposed]<=threshold: return reference
        return np.where(legal,reference*np.maximum(0,1-strength)+strength*advantage,-1e6)

    def scores(self,view,previous=None):
        if previous is None:
            if view.last_move is None: self.reset()
            previous=self.previous; self.previous=(view.fuel_distance,view.repair_distance)
        ref=self.anchor_scores(view,previous,self.hybrid[0])
        if self.hybrid[1]==0: return ref
        return self.hybrid_rank(view,self.parts(view,previous),ref,self.hybrid)
