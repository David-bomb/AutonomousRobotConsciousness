"""Conditional map particles from train templates and tempered, sensor-scored edge exchanges."""
if __package__:
    from .common import HERE,MOVES,base,np
else:
    from common import HERE,MOVES,base,np
from functools import lru_cache
import ctypes,json
from pathlib import Path
from maze.grid import destination
INT=np.ctypeslib.ndpointer(dtype='int32',flags='C_CONTIGUOUS');FLOAT=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
@lru_cache(4)
def engine(prior='maps.bin',native='topo.dll'):
    lib=ctypes.CDLL(str(HERE/native));lib.load_prior.argtypes=[ctypes.c_char_p];lib.load_prior.restype=ctypes.c_int
    if lib.load_prior(str(HERE/prior).encode())!=1:raise ValueError('Cannot load trained map prior')
    lib.infer.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*4),INT,INT,INT,ctypes.c_int,FLOAT,FLOAT];lib.infer.restype=ctypes.c_int
    return lib

def conditional(v,prev,effort=28,prior='maps.bin',native='topo.dll'):
    if max(v.fuel,v.health)>=80 or min(v.fuel_distance,v.repair_distance)<=0:return None
    legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES]);
    if legal.sum()<2:return None
    g=v.memory;h=len(g);w=len(g[0]);x,y=v.position;flat=''.join(g);loc={k:[i for i,c in enumerate(flat) if c==k] for k in 'FR'}
    if len(loc['F'])!=2 or len(loc['R'])!=2:return None
    for i in loc['F']+loc['R']:
        if all(flat[i+dy*w+dx]!='?' for dy in (-1,0,1) for dx in (-1,0,1)):return None
    s=np.asarray(loc['F']+loc['R']+[x+v.dx+(y+v.dy)*w],dtype='i4');old=-1
    if v.last_move and all(z is not None for z in prev):
        dx,dy=v.last_move.value if v.moved else (0,0);old=x-dx+(y-dy)*w
    vals=np.asarray([v.fuel_distance,v.repair_distance,*[-1 if z is None else z for z in prev]],dtype='i4');stock=np.array([v.fuel,v.health],dtype='i4');out=np.empty((3,8,6));info=np.empty(16)
    ok=engine(prior,native).infer(flat.encode(),w,h,x+y*w,old,s,vals,stock,effort,out,info)
    return (legal,out,info) if ok else None

def adjustment(v,base_q,sample,name,pair=(None,None)):
    if sample is None:return base_q
    if name.startswith('probe'):
        original,values=sample;mask,out,info=original;q=base_q.copy();b=int(q.argmax());f=v.fuel-v.fuel_distance;r=2*v.health-1-v.repair_distance;kind=int(r<f);probe=.62*values[0]+.38*values[1]
        if info[1]>2:return q
        if name.startswith('probePlan'):
            guide=.6*out[0,:,2]+.4*out[1,:,3];th=.46;lo=.79
            if info[7]<.48 or info[1]>1:return q
        else:
            guide=.72*out[0,:,kind]+.28*out[1,:,kind];th=.46;lo=.79
            if min(f,r)>6 or min(f,r)<0:return q
        if name in ('probeAdapt','probePlanAdapt'):
            guide=guide+.7*(probe[:,3]-probe[b,3])-.65*(probe[:,2]-probe[b,2])-.42*(probe[:,1]-probe[b,1])
        i=int(np.where(mask,guide,-1.e5).argmax());
        if i==b or guide[i]<lo or guide[i]-guide[b]<th:return q
        if name in ('probeRisk','probePlanRisk') and (probe[i,1]>.035+probe[b,1] or probe[i,2]>.07+probe[b,2] or probe[i,3]<probe[b,3]-.075):return q
        q[i]=q[b]+max(1.,abs(q[b])*.01);return q
    if name.startswith('site'):
        if __package__:
            from .station_model import predict_specific
        else:
            from station_model import predict_specific
        original,extra=sample;mask,out,info=original;prediction=predict_specific(v,pair);q=base_q.copy();b=int(q.argmax());di=extra[:,:40].reshape(3,8,5);dirs=.55*di[0]+.30*di[1]+.15*di[2];p=prediction[:,3].copy();w=prediction[:,1];route=dirs@p;wit=dirs@w
        if name in ('siteFuel','siteTight'):
            kind=0 if v.fuel-v.fuel_distance<=2*v.health-1-v.repair_distance else 2;urgent=min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
            if urgent> (5 if name=='siteFuel' else 2) or urgent<0:return base_q
            guide=.65*(dirs[:,kind:kind+2]@prediction[kind:kind+2,0])+.20*out[0,:,kind//2]+.15*route;threshold=.43;minimum=.77
        elif name=='siteWitness':guide=.6*wit+.25*route+.15*out[1,:,3];threshold=.43;minimum=.79
        elif name=='sitePlan':guide=.68*route+.18*wit+.14*out[1,:,2];threshold=.36;minimum=.73
        elif name=='siteEarly':
            if info[6]>4:return base_q
            guide=.54*route+.31*wit+.15*out[1,:,2];threshold=.42;minimum=.77
        elif name=='siteStrong':guide=.64*route+.2*wit+.16*out[1,:,2];threshold=.54;minimum=.84
        else:raise KeyError(name)
        if info[1]>2:return base_q
        i=int(np.where(mask,guide,-1).argmax());
        if guide[i]<minimum or guide[i]-guide[b]<threshold:return base_q
        q[i]=q[b]+max(1.,abs(q[b])*.01);return q
    if name.startswith('term'):
        if __package__:
            from .fork_model import proposals,terminal_ranking
        else:
            from fork_model import proposals,terminal_ranking
        sensor,stock=sample;items=proposals(v,pair,base_q,sensor,stock)
        if not items:return base_q
        ranking=terminal_ranking(items);expected,priority,selected=ranking[0];level=int(name[4:]);cutoff=[.015,.04,.08,.12,.18,.07,.045,.045][level]
        if expected<cutoff or priority<.32:return base_q
        if level==5 and sensor[2][1]>1:return base_q
        if level==6 and sensor[2][6]>6:return base_q
        if level==7 and v.fuel-v.fuel_distance>5:return base_q
        q=base_q.copy();q[selected]=q.max()+max(1.,abs(q.max())*.01);return q
    mask,out,info=sample;q=base_q.copy();old=int(q.argmax());f=v.fuel-v.fuel_distance;r=2*v.health-1-v.repair_distance;kind=int(r<f)
    if name.startswith('learn'):
        if __package__:
            from .value_model import action_features,infer_head
        else:
            from value_model import action_features,infer_head
        z=infer_head(action_features(v,pair,base_q,sample),mask);level=int(name[5:]);alive=1/(1+np.exp(-np.clip(z[:,1],-40,40)))
        config=[(.45,.3,1.,.0),(.85,.4,.92,.0),(1.3,.65,.83,.0),(1.7,.7,.76,.05),(.7,1.35,.82,.10),(1.0,1.65,.65,.19),(.8,1.8,.76,.12),(1.3,.75,.90,.04)][level]
        advantage,viability,old_limit,gain=config;guide=z[:,0]+viability*z[:,1]-.35*z[:,4];i=int(np.where(mask,guide,-1.e6).argmax());
        if i==old or guide[i]-guide[old]<advantage or alive[old]>old_limit or alive[i]-alive[old]<gain:return q
        if level==6 and (info[1]>1 or info[12]<2):return q
        if level==7 and (v.fuel-v.fuel_distance>5 or info[2]<2):return q
        q[i]=q[old]+max(1.,abs(q[old])*.01);return q
    if name in ('jointSite','jointFuel','jointPlan','jointRepair','familyPlan','familyCert','familyFuel','familyStrong'):
        if info[1]>1 or info[7]<.48:return q
        inferred_fuel_first=v.fuel+info[6] <= v.health+int(info[6])//2
        if name in ('jointFuel','familyFuel') and not inferred_fuel_first:return q
        if name=='jointRepair' and inferred_fuel_first:return q
        if name=='familyStrong' and (info[1] or info[12]<2):return q
        if name in ('jointPlan','familyPlan','familyStrong'):guide=.6*out[0,:,2]+.4*out[1,:,3];threshold=.46;minimum=.79
        else:guide=.65*out[0,:,3]+.2*out[1,:,3]+.15*out[0,:,2];threshold=.41;minimum=.73
    elif name=='credible':
        if info[1] or info[12]<2 or min(f,r)>2 or min(f,r)<0:return q
        guide=.72*out[2,:,kind]+.28*out[0,:,kind];threshold=.45;minimum=.79
    elif name=='guidedCert':
        if info[1] or info[12]<2 or info[7]<.7:return q
        guide=.55*out[2,:,3]+.45*out[1,:,2];threshold=.5;minimum=.8
    elif name=='tight':
        if min(f,r)>6 or min(f,r)<0 or info[1]>3:return q
        guide=out[0,:,kind];threshold=.24; minimum=.68
    elif name=='plan':
        if info[1]>3:return q
        guide=.65*out[1,:,2]+.35*out[0,:,2];threshold=.34;minimum=.68
    elif name=='cert':
        if info[1]>2 or info[7]<.55:return q
        guide=.70*out[2,:,3]+.30*out[1,:,2];threshold=.37;minimum=.73
    elif name=='joint':
        if info[1]>2:return q
        guide=.48*out[1,:,2]+.32*out[2,:,3]+.2*out[0,:,kind];threshold=.26;minimum=.64
    elif name=='exact':
        if info[2]<3 or info[4]<2:return q
        guide=.62*out[1,:,2]+.38*out[2,:,3];threshold=.40;minimum=.76
    else:raise KeyError(name)
    i=int(np.where(mask,guide,-1).argmax());
    if guide[i]<minimum or guide[i]-guide[old]<threshold:return q
    q[i]=q[old]+max(1.,abs(q[old])*.01);return q

def module_for(name):
    if name.startswith('probe'):return 'probe.dll'
    if name.startswith('family'):return 'family.dll'
    if name.startswith('site'):return 'station.dll'
    if name in ('jointSite','jointFuel','jointPlan','jointRepair'):return 'joint.dll'
    return 'connected.dll' if name.startswith('learn') or name in ('credible','guidedCert') else 'topo.dll'

def prepare(v,pair,name,cache=None):
    modules=('connected.dll','joint.dll') if name.startswith('term') else (module_for(name),)
    data=[]
    for file in modules:
        def compute():
            s=conditional(v,pair,native=file)
            if s is not None and file=='probe.dll':
                extra=np.empty((3,8,7));lib=engine('maps.bin',file);lib.probe_readout.argtypes=[FLOAT];lib.probe_readout(extra);return s,extra
            if s is not None and file=='station.dll':
                extra=np.empty((3,52));lib=engine('maps.bin',file);lib.site_readout.argtypes=[FLOAT];lib.site_readout(extra);return s,extra
            return s
        key=(v,pair,file)
        if cache is None:s=compute()
        else:
            if key not in cache:cache[key]=compute()
            s=cache[key]
        if s is None:return None
        data.append(s)
    return tuple(data) if len(data)>1 else data[0]

class Controller:
    def __init__(self,name):self.incumbent=base();self.name=name;self.prev=(None,None)
    def scores(self,v,previous=None):
        if previous is None:
            previous=self.prev if v.last_move else (None,None);self.prev=(v.fuel_distance,v.repair_distance)
        previous=tuple(previous);q=np.asarray(self.incumbent.scores(v,previous));return adjustment(v,q,prepare(v,previous,self.name),self.name,previous)
    def reset(self):self.prev=(None,None)
    def choose(self,v):return MOVES[int(self.scores(v).argmax())]
def load(weights=None):
    config=json.loads((HERE/'weights.json').read_bytes() if weights is None else weights if isinstance(weights,bytes) else Path(weights).read_bytes());return Controller(config['name'])




