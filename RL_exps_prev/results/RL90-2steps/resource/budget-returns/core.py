import importlib
if __package__:
    from .banks import HERE,RUN,DIP
else:
    from banks import HERE,RUN,DIP
source=importlib.import_module("results.RL90-2steps.origin.arrival-arbitration.sources")
feature_source=importlib.import_module("results.RL90-2steps.origin.arrival-arbitration.features")
np=source.np;MOVES=source.MOVES;Status=source.Status
def env_for(r,delta=(0,0)):
    return source.env_for(dict(r,fuel=r["fuel"]+delta[0],health=r["health"]+delta[1]))
def legal(v):
    return [i for i,m in enumerate(MOVES) if source.destination(v.window,(1,1),m) is not None]
def q9(v,pair):return source.q9(v,pair)

def indicators(v):
    pair=(None,None);qs=source.choices(v,pair);base=int(qs[0].argmax());allowed=legal(v)
    first=source.policies()[0].first
    learner=source.policies()[0].net.net
    first_x,mask,_,path,space=first.inputs(v,pair)
    act,order=first.predict(learner,v,pair)
    result={};names=None
    for a in allowed:
        old,z=feature_source.describe(v,pair,qs,a)
        extra=[];labels=[]
        for tag,values in (("path",path),("space",space),("first-head",act)):
            mat=np.asarray(values).reshape(8,-1)
            for j in range(mat.shape[1]):
                labels.append(f"{tag}-{j}-diff");extra.append(float(mat[a,j]-mat[base,j]))
                labels.append(f"{tag}-{j}-absolute");extra.append(float(mat[a,j]))
        for j,p in enumerate(order):
            labels.append(f"order-{j}");extra.append(float(p))
        names=old+labels;result[str(a)]=z+extra
    return names,result,base,[int(q.argmax()) for q in qs]

def advance(e,a):
    v=e.view;e.step(MOVES[a]);assert e.moved
    return v.fuel_distance,v.repair_distance
