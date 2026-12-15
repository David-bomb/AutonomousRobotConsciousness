"""Selection of a first-step alternative and compact predictors of a measured terminal change."""
from functools import lru_cache
if __package__:
    from .common import np,HERE
    from .value_model import action_features,infer_head
else:
    from common import np,HERE
    from value_model import action_features,infer_head

def proposals(v,pair,q,sensor,stock):
    if sensor is None or stock is None:return []
    m,s,info=sensor;_,t,j=stock;b=int(q.argmax());raw=action_features(v,pair,q,sensor);z=infer_head(raw,m);vi=1/(1+np.exp(-np.clip(z[:,1],-35,35)));sr=z[:,0]+1.1*z[:,1]-.36*z[:,4];tight=int(2*v.health-1-v.repair_distance<v.fuel-v.fuel_distance);firstF=v.fuel+info[6]<v.health+int(info[6])//2
    pref=np.stack([s[0,:,tight],s[1,:,2],s[1,:,3],t[0,:,3],t[1,:,2],.54*t[0,:,3]+.46*s[1,:,2],np.tanh((sr-sr[b])/2),vi]);best=pref[:,m].max(1,keepdims=True);rel=pref-pref[:,b,None];out=[]
    global_x=[v.fuel/40,v.health/40,v.fuel_distance/30,v.repair_distance/30,np.clip((v.fuel-v.fuel_distance)/8,-2,3),np.clip((2*v.health-1-v.repair_distance)/12,-2,3),float(firstF),float(tight),info[6]/20,info[7],min(2,info[1]/4),min(2,j[1]/4),np.log1p(info[12])/3,np.log1p(j[12])/3,*info[8:12],*j[8:12],np.log1p(info[2])/4,np.log1p(j[2])/4]
    for a in np.flatnonzero(m):
        if a==b:continue
        strongest=float(max(rel[0,a]-.1,rel[1,a],rel[2,a]-.1,rel[3,a],rel[4,a],rel[5,a],rel[6,a],rel[7,a]*1.4))
        if strongest<.14:continue
        plaus=float(np.mean(pref[:6,a]>=best[:6,0]-.08));priority=strongest+.30*plaus-.14*(info[1]>2)-.12*(j[1]>2)
        x=np.array([*global_x,raw[a,0],raw[a,1],raw[a,3],raw[a,4],raw[b,3],raw[b,4],vi[a],vi[b],*(pref[:,a]),*rel[:,a],plaus,priority],dtype='f4');out.append((float(priority),int(a),x))
    return sorted(out,key=lambda e:(-e[0],e[1]))

@lru_cache(1)
def parameters():
    with np.load(HERE/'terminal.npz') as p:return dict(p)
def terminal_ranking(items):
    p=parameters();out=[]
    for priority,a,x in items:
        n=np.clip((x-p['mean'])/p['std'],-3,3);f=n@p['projection'];expected=float(n@p['linear']+np.tanh(f)@p['nonlinear']+p['bias']);out.append((expected,priority,a))
    return sorted(out,reverse=True)
