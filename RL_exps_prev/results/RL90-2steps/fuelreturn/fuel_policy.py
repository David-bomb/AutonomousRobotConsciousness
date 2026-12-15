"""Frozen score adjustments for a finite fuel excursion after a service window is revealed."""
import ctypes,json
from functools import lru_cache
from pathlib import Path
import numpy as np
from runtime import HERE,MOVES,frozen_posteriors
from spatial_model import SensorImage
from release_phase import fields as phase_fields
from departure_v2 import load as frozen_v2

lib=ctypes.CDLL(str(HERE/'fuelreturn.dll')).fuels
lib.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*8),np.ctypeslib.ndpointer(np.float64),np.ctypeslib.ndpointer(np.int32)]
lib.restype=None

@lru_cache(1)
def image():return SensorImage(HERE.parent/'survey/spatial.pt')
@lru_cache(1)
def older():return frozen_v2()
@lru_cache(512)
def coverage(memory):
    result=[0,0]
    for y,line in enumerate(memory):
        for x,c in enumerate(line):
            if c in 'FR':
                k=int(c=='R');result[k]=max(result[k],sum(3-row[x-1:x+2].count('?') for row in memory[y-1:y+2]))
    return tuple(result)
@lru_cache(256)
def room_cells(memory):
    return sum(row[x] in '.BFR' for row in memory[2:-1:2] for x in range(2,len(row)-1,2))
def raw(v,mode):
    if mode=='learned':
        from gate_model import moves
        return moves(v)
    if mode=='witness':
        w=len(v.memory[0]);p=v.position[0]+w*v.position[1];x=np.zeros((8,12))
        witness()(''.join(v.memory).encode(),w,len(v.memory),p,p+w*v.dy+v.dx,v.fuel,v.health,x)
        return x
    if mode[0]=='proof':
        from survival import admissible
        return admissible(v,mode[1])
    if mode=='phase':return phase_fields(v,False)
    if mode=='prior':return phase_fields(v,True)
    if mode=='v2':return older().decide(v)
    if mode=='geometry':
        w=len(v.memory[0]);pos=v.position[0]+w*v.position[1]
        x=np.zeros((8,28));facts=np.zeros(25,np.int32)
        lib(''.join(v.memory).encode('ascii'),w,len(v.memory),pos,pos+v.dx+w*v.dy,v.fuel,v.health,
            v.fuel_distance,v.repair_distance,x,facts)
        return x,facts
    if mode=='inferred':
        return phase_fields(v,True)[1][0]
    if mode[0]=='image':return image().gradients(v,mode[1])
    return frozen_posteriors(v,mode[1])[-1]

@lru_cache(1)
def witness():
    f=ctypes.CDLL(str(HERE/'witness.dll')).exit_support
    f.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*6),np.ctypeslib.ndpointer(np.float64)];f.restype=None
    return f

def options(kind):
    std=dict(limit=8,extra=8,unknown=False,head=0,tail=-1,margin=10,scope=0)
    if kind=='refuel':
        return [dict(std,limit=lim,extra=gain,unknown=unknown,head=h)
                for unknown,h in [(False,0),(True,0),(True,1)] for lim,gain in [(2,3),(4,8),(8,8),(12,14),(20,18)]]
    if kind=='exit':
        return [dict(std,limit=-100,tail=tail,margin=margin,scope=scope)
                for scope in (0,1) for tail,margin in [(0,12),(1,8),(2,4),(3,0),(5,8),(6,4),(9,4),(10,0),(13,3)]]
    if kind=='handover':
        return [dict(std,limit=-100,variant=i) for i in range(12)]
    if kind=='direct':
        return [dict(std,limit=-100,tail=t,scope=0,margin=m) for t,m in [(0,10),(2,4),(5,6),(9,4)]]+[
            dict(std,limit=-100,service=s,mix=m,threshold=t) for s,m,t in
                [(0,.5,8),(0,.8,16),(0,.25,30),(1,.5,8),(1,.8,16),(2,.5,12)]]
    if kind=='launch':
        return [dict(std,limit=-100,launch=j) for j in (0,1,2,4,5,6,8,9,10,12,13,14)]
    if kind=='witness':
        return [dict(std,limit=-100,support=j) for j in (0,1,3,4,6,8,9,11)]
    if kind=='surveys':
        return options('witness')+[options('launch')[j] for j in (0,2,4,7,9)]
    if kind=='learned':
        return [dict(std,limit=-100,learned=j,early=use,confidence=c) for j,use,c in
                [(0,False,0),(2,False,0),(3,False,0),(6,False,0),(9,False,0),(11,False,0),
                 (0,True,.45),(0,True,.70),(3,True,.45),(6,True,.45),(9,True,.28),(11,True,.28)]]
    if kind=='combination':
        service=options('direct')[9];guard=options('proof')[0];late=options('surveys')
        return [dict(chain=[service,late[j],guard]) for j in (0,1,2,4,5,6,7,10)]+[
            dict(chain=[service,late[7]]),dict(chain=[late[7],guard]),dict(chain=[service,late[10]])]
    if kind=='ensemble':
        return [dict(std,limit=-100,ensemble=i) for i in range(12)]
    if kind=='proof':
        return [dict(std,limit=-100,proof='bound',blend=b,reach=c) for b,c in [(0,0),(.5,3),(1,8)]]+[
            dict(std,limit=-100,proof='estimate',blend=b,reach=3,ratio=r) for b,r in [(0,1.),(.7,.7),(.7,1.),(.7,1.4),(.7,2.)]]
    raise KeyError(kind)

def applicable(v,config):
    d=v.fuel_distance
    if 'late_only' in config:return applicable(v,config['late_only'])
    if 'early_only' in config:return applicable(v,config['early_only'])
    if 'chain' in config:return any(applicable(v,c) for c in config['chain'])
    if 'learned' in config:
        cf,cr=coverage(v.memory)
        return min(cf,cr)==9 or config['early'] and cf==9
    if 'proof' in config:
        tight=min(v.fuel-d,2*v.health-v.repair_distance)
        return tight<=config['reach'] and max(coverage(v.memory))==9
    if 'variant' in config:
        return max(coverage(v.memory))==9
    if 'launch' in config or 'support' in config or 'ensemble' in config:return min(coverage(v.memory))==9
    if 'service' in config:
        cf,cr=coverage(v.memory);k=config['service']
        return cr==9 and cf<9 and k!=1 and 0<=v.fuel-d<=config['threshold'] or (
            cf==9 and cr<9 and k!=0 and 0<=2*v.health-1-v.repair_distance<=config['threshold'])
    if not (0<=v.fuel-d<=config['limit'] and d>0 and 100-v.fuel-d>=config['extra']) and config['tail']<0:return False
    cf,cr=coverage(v.memory)
    return (max(cf,cr)==9 and 0<=v.fuel-d<=config['limit'] and d>0 and 100-v.fuel-d>=config['extra'] or
            config['tail']>=0 and cf==9 and (cr<9 or config['scope']))

def adjust(v,pair,base,late,config,get=raw):
    if 'late_only' in config:return adjust(v,pair,base,late,config['late_only'],get) if late else base
    if 'early_only' in config:return base if late else adjust(v,pair,base,late,config['early_only'],get)
    if 'chain' in config:
        out=base
        for c in config['chain']:
            if applicable(v,c):out=adjust(v,pair,out,late,c,get)
        return out
    cf,cr=coverage(v.memory)
    if max(cf,cr)<9:return base
    if 'proof' in config:
        if not applicable(v,config):return base
        x=get(v,('proof',tuple(pair)));legal=x[:,0]>.5;ok=x[:,1]>.5
        if not ok.any():return base
        own=int(base.argmax());acceptable=ok.copy()
        k=int(2*v.health-v.repair_distance<v.fuel-v.fuel_distance)
        distance=(v.fuel_distance,v.repair_distance)[k];stock=(v.fuel,2*v.health)[k]
        use_est=config['proof']=='estimate' and stock-distance<=1
        if use_est and distance>0:
            geom,info=get(v,'geometry')
            if min(info[2]/2.,info[1]*2.5)>stock*config['ratio'] and not info[24]:
                plausible=(x[:,3+k]<distance)&ok
                certain=(geom[:,3+k]>.5)&plausible
                if certain.any():acceptable=certain
                elif plausible.any():acceptable=plausible
        if acceptable[own]:return base
        rank=(base-base[legal].max())/max(.3,base[legal].std())
        if config['blend']:
            grad=get(v,('image',tuple(pair)))[:,k]
            rank=rank*.2+config['blend']*grad
        return np.where(acceptable,rank,-1.e9)
    if 'variant' in config:
        if not late:return base
        x,s=get(v,'phase');old=get(v,'v2')
        if old is None or s[0]:return base
        i=config['variant']
        if i==0:return old
        if i==1:return old if s[2] else base
        if i==2:return base if s[2] else old
        if i==3:return old if v.fuel_distance>=35 or v.fuel<=55 else base
        if i==4:return old if v.fuel_distance<=35 and v.fuel>=40 else base
        if i==5:return old if get(v,'prior')[1][0]==0 else base
        jj,ss=(x,s) if s[2] else get(v,'prior')
        if ss[0] or not ss[2]:return base
        guide=jj[:,(1,2,4,3,4,2)[i-6]]
        if i>=9:
            legal=np.array([bool(ss[3]&(1<<k)) for k in range(8)])
            scale=max(1.,base[legal].std())
            return np.where(legal,2*guide+base/scale*.4,-1e9)
        return np.where([bool(ss[3]&(1<<k)) for k in range(8)],20*guide+.01*jj[:,1]+.001*jj[:,2],-1e9)
    if any(k in config for k in ('launch','support','learned','ensemble')):
        speculative='learned' in config and config['early'] and cf==9
        if (not late or min(cf,cr)<9) and not speculative:return base
        x,s=get(v,'phase')
        if s[0] or s[2]:return base
        xx,ss=get(v,'prior')
        if ss[0] or ss[2]:return base
        legal=np.array([bool(s[3]&(1<<a)) for a in range(8)])
        if 'ensemble' in config:
            idx=config['ensemble'];u=get(v,'witness');pred,confidence=get(v,'learned')
            x1=u[:,11];x2=u[:,1];n=pred[:,(0,3,9,11)[idx%4]]
            if idx<2:guide=x1 if x1[legal].max()>.5 else n
            elif idx<4:guide=n if confidence[(0,3,9,11)[idx%4]]>(.48 if idx==2 else .7) else x1
            elif idx<8:
                native=get(v,'geometry')[0][:,17]
                c=(.4,.7,1.,1.3)[idx-4]
                guide=x1+.35*x2+c*n+.45*native
            else:
                rooms=room_cells(v.memory)>=2;net=pred[:,0]
                if idx==8:guide=x2 if rooms else net
                if idx==9:guide=net if rooms else x1
                if idx==10:guide=x2 if rooms else .8*x1+net
                if idx==11:guide=x1 if rooms else .35*x2+net
        elif 'learned' in config:
            proposals,confidence=get(v,'learned');j=config['learned'];guide=proposals[:,j]
            if (not late or min(cf,cr)<9) and confidence[j]<config['confidence']:return base
        elif 'support' in config:guide=get(v,'witness')[:,config['support']]
        else:
            geom,info=get(v,'geometry');guide=geom[:,12+config['launch']]
        if guide[legal].max()<.5:return base
        return np.where(legal,4*guide+.05*(base-base[legal].max())/max(1.,base[legal].std()),-1.e9)
    if 'service' in config:
        if late or not applicable(v,config):return base
        geom,info=get(v,'geometry');legal=geom[:,0]>.5
        if info[24]:return base
        k=int(cf==9);d=(v.fuel_distance,v.repair_distance)[k]
        can=(geom[:,5+k]>.5)&legal;sure=geom[:,3+k].copy()
        if v.moved and pair[k] is not None:
            dx,dy=v.last_move.value;a=next(i for i,m in enumerate(MOVES) if m.value==(-dx,-dy))
            can[a]=pair[k]<d;sure[a]=float(pair[k]<d)
        mix=config['mix'];guide=mix*get(v,('image',tuple(pair)))[:,k]+(1-mix)*get(v,('path',tuple(pair)))[:,k]
        guide=guide+2*sure;guide[~can]=-100
        if guide[legal].max()<=0:return base
        qb=np.maximum(-3.,(base-base[legal].max())/max(.5,base[legal].std()))
        return np.where(legal,guide+.15*qb,-1.e9)
    gap=v.fuel-v.fuel_distance
    may_refuel=0<=gap<=config['limit'] and v.fuel_distance>0 and 100-v.fuel-v.fuel_distance>=config['extra']
    may_exit=config['tail']>=0 and cf==9 and (cr<9 or config['scope'])
    if not (may_refuel or may_exit):return base
    geometry,info=get(v,'geometry');legal=geometry[:,0]>.5
    if info[24] or late and get(v,'inferred'):return base
    d=v.fuel_distance;h=2*v.health-1;gap=v.fuel-d
    base_scaled=np.zeros(8);base_scaled[legal]=(base[legal]-base[legal].max())/max(.5,float(base[legal].std()))
    if gap<=config['limit'] and d>0 and gap>=0:
        trusted=info[3]<=min(v.fuel,h)
        leg=info[3] if trusted else d
        gain=100-v.fuel-leg
        can_spare=h>=2*leg+8 or info[7]<=v.fuel
        if (trusted or config['unknown']) and gain>=config['extra'] and can_spare:
            if trusted:
                guide=geometry[:,1]
            else:
                can=(geometry[:,5]>.5)&legal;sure=geometry[:,3].copy()
                if v.moved and pair[0] is not None:
                    dx,dy=v.last_move.value;k=next(i for i,m in enumerate(MOVES) if m.value==(-dx,-dy))
                    can[k]=pair[0]<d;sure[k]=float(pair[0]<d)
                guide=get(v,('image' if config['head']==0 else 'path',tuple(pair)))[:,0].copy()+2*sure
                guide[~can]=-100
            if guide[legal].max()>.5:return np.where(legal,4.*guide+.04*base_scaled,-1.e9)
    feat=config['tail']
    if feat>=0 and cf==9 and (cr<9 or config['scope']==1 and not info[5]) and info[8+feat]>=config['margin']:
        q=geometry[:,12+feat]
        if q[legal].max()>.5:return np.where(legal,3*q+.04*base_scaled,-1.e9)
    return base

class Policy:
    def __init__(self,config):self.config=config
    def adjust(self,view,previous,base_scores,late=False):return adjust(view,previous or (None,None),base_scores,late,self.config)
    def scores(self,view,previous=(None,None)):
        from runtime import scores
        previous=previous or (None,None)
        q,late=scores(view,previous)
        return self.adjust(view,previous,q,late)
def load(path=None):
    return Policy(json.loads(Path(path or HERE/'weights.json').read_bytes())['weights'])

def load_late(path=None):
    return Policy({'late_only':load(path).config})
