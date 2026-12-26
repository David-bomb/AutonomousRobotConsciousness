"""Terminal route options selected afresh from ordinary memory and the previous two readings."""
import ctypes
from functools import lru_cache
from pathlib import Path
if __package__:from .public_runtime import np,first_policy,fields,MOVES
else:from public_runtime import np,first_policy,fields,MOVES
HERE=Path(__file__).resolve().parent
@lru_cache(1)
def native():
    fn=ctypes.CDLL(str(HERE/"terminal_routes.dll")).route_features
    flt=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    fn.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*12),flt,flt];fn.restype=ctypes.c_int
    return fn
@lru_cache(4096)
def region(v):
    if min(first_policy.coverage(v.memory))<9:return None
    x,known=fields(v,False)
    if known[0]:return None
    y,prior=fields(v,True)
    if prior[0]:return None
    return bool(known[2] or prior[2]),known[3]
@lru_cache(4096)
def board(v,h):
    w=len(v.memory[0]);p=v.position[0]+v.position[1]*w;g=p+v.dx+w*v.dy
    dx,dy=v.last_move.value if v.last_move and v.moved else (0,0)
    old=p-dx-dy*w if v.last_move else -1
    out=np.zeros((8,24));info=np.zeros(12)
    mask=native()("".join(v.memory).encode(),w,len(v.memory),p,g,old,v.fuel,v.health,v.fuel_distance,v.repair_distance,
                  -1 if h[0] is None else h[0],-1 if h[1] is None else h[1],10,out,info)
    legal=(mask&(1<<np.arange(8)))!=0
    return out,info,legal
def action(v,h,base,cfg):
    if isinstance(cfg,dict):
        if cfg.get('type')=='effect':
            if __package__:from .effect_gate import action as risk_effect
            else:from effect_gate import action as risk_effect
            return risk_effect(v,h,base,cfg)
        if cfg.get('type')=='frontier':
            if __package__:from .frontier_option import action as frontier_macro
            else:from frontier_option import action as frontier_macro
            return frontier_macro(v,h,base,cfg)
        if cfg.get('type')=='safe':
            if __package__:from .safe_route import action as safe_action
            else:from safe_route import action as safe_action
            return safe_action(v,h,base,cfg)
        if cfg.get('type')=='look':
            if __package__:from .visible_rollout import action as look_action
            else:from visible_rollout import action as look_action
            return look_action(v,h,base,cfg)
        if cfg.get('type')=='proof':
            if __package__:from .certified import action as proof_action
            else:from certified import action as proof_action
            return proof_action(v,h,base,cfg)
        if cfg.get('type')=='guard':
            if __package__:from .route_guard import action as choose_guard
            else:from route_guard import action as choose_guard
            return choose_guard(v,h,base,cfg)
        if cfg.get('type')=='risk':
            if __package__:from .risk_gate import action as choose_risk
            else:from risk_gate import action as choose_risk
            return choose_risk(v,h,base,cfg)
        if cfg.get('type')=='conditional':
            if __package__:from .conditional import action as sample_action
            else:from conditional import action as sample_action
            return sample_action(v,h,base,cfg)
        if cfg.get("type")=="learned":
            if __package__:from .option_actor import choose
            else:from option_actor import choose
            return choose(v,h,base,cfg)
        if __package__:from .front import action as frontier_action
        else:from front import action as frontier_action
        return frontier_action(v,h,base,cfg)
    reg=region(v)
    if reg is None:return base
    safe,_=reg
    margin,ret,goal,plan,commit,allow_safe,min_adv=cfg
    sf=v.fuel-v.fuel_distance;sh=2*v.health-1-v.repair_distance
    if (safe and not allow_safe) or (sf>margin and sh>margin and not plan):return base
    x,info,legal=board(v,h)
    if legal.sum()<2:return base
    # One actual F descent consumes one unit and reduces its reading by one.
    # The same pressure condition therefore continues to hold along a returning leg.
    rf=(0<=sf<=margin and v.fuel_distance>0);rr=(0<=sh<=margin and v.repair_distance>0)
    exit_only=sf<0 or sh<0
    risk=sf<=margin or sh<=margin
    if not risk and (safe or not plan):return base
    candidate=np.zeros(8);mode=False
    opt=x[:,1]+.18*x[:,3]+.35*x[:,0]-.032*x[:,2]
    direct=.52*x[:,6]+.28*x[:,14]+.2*x[:,22]+.14*x[:,12]-.012*x[:,16]
    if info[4]>.04:direct+=.40*opt
    if exit_only and goal:
        candidate+=goal*direct;mode=True
    if not exit_only and (rf or rr) and ret:
        fi=rf and (not rr or sf<=sh)
        proof=x[:,17 if fi else 18];grad=x[:,4 if fi else 5]
        reaches=x[:,12].max()
        support=x[:,7:9].sum(1).max() if fi else x[:,9:11].sum(1).max()
        # At small positive slack a known return can be worthwhile even when a
        # few uncertain maps permit a direct exit. Never reject an exact finish.
        if reaches<=commit or support>.58 or info[3]>min(v.fuel,2*v.health-1):
            candidate+=ret*(.66*proof+.50*grad+.12*opt);mode=True
    if plan and (risk or not safe) and info[4]>.03:
        candidate+=plan*opt;mode=True
    if not mode:return base
    b=int(np.where(legal,candidate,-1000).argmax())
    if not legal[b] or candidate[b]-candidate[base]<min_adv:return base
    return b
MENU={
    "return2":[2,1,0,0,.55,0,.27],"return6":[6,1,0,0,.75,0,.27],"return12":[12,1,0,0,.9,0,.27],
    "exit":[0,0,1,0,0,0,.24],"exitwide":[0,0,1,0,0,1,.12],
    "both":[4,1,1,0,.72,0,.23],"bothwide":[9,1,1,0,.90,1,.21],
    "joint":[6,.70,.63,.45,.65,0,.25],"slowplan":[3,.4,.55,.75,.4,0,.47],
    "plan":[0,0,0,1,0,0,.28],"planfirm":[2,.35,.45,.8,.40,1,.56],
    "return1":[1,1,0,0,.90,1,.26]}
