"""A common action representation for ordinary, approximate and privileged ablations."""
from functools import lru_cache
if __package__:
    from .runtime_local import np,fp,MOVES,scores
    from .history import evidence,route_features
else:
    from runtime_local import np,fp,MOVES,scores
    from history import evidence,route_features
@lru_cache(1500)
def ordinary(v,pair):
    core,mask,baseline,path,space=fp.inputs(v,pair)
    parent=scores(v,pair);own=int(parent.argmax())
    gap=np.clip((parent-parent[own])/max(.4,float(parent[mask].std())),-5,0)
    x,y=v.position;w=len(v.memory[0]);h=len(v.memory)
    counts=sum(row.count("?") for row in v.memory)
    dF,dR=v.fuel_distance,v.repair_distance
    df0,dr0=pair
    xx=[]
    for i,move in enumerate(MOVES):
        dx,dy=move.value
        revealed=sum(v.memory[yy][xx]=="?" for yy in range(max(0,y+dy-1),min(h,y+dy+2)) for xx in range(max(0,x+dx-1),min(w,x+dx+2)))
        xx.append([float(i==own),gap[i],float(move==v.last_move),*path[i],*space[i],
                  revealed/5,dx*np.sign(v.dx),dy*np.sign(v.dy),v.fuel/45,v.health/45,(2*v.health-v.fuel)/45,
                  dF/40,dR/40,(v.fuel-dF)/20,(2*v.health-dR)/30,
                  0 if df0 is None else dF-df0,0 if dr0 is None else dR-dr0,
                  (w*h-counts-4)/120,w/35,h/35,mask.sum()/8])
    return np.asarray(xx,np.float32),parent,mask
def packed(v,pair,modes,truth=None):
    ev=evidence(v,pair)
    if ev is None:return None,None
    common,parent,mask=ordinary(v,pair)
    result={}
    for mode in modes:
        if mode=="none":result[mode]=common
        else:result[mode]=np.concatenate([common,route_features(v,ev,mode,truth)],1)
    return result,ev
