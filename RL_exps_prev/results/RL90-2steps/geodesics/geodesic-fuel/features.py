from functools import lru_cache
import importlib,math
import numpy as np
if __package__:
    from .common import MOVES,legal
    from .search import walks,strict,joint
else:
    from common import MOVES,legal
    from search import walks,strict,joint

SIMPLE_CAP=350;JOINT_CAP=1000

@lru_cache(2048)
def stations(memory):return {s:[(x,y) for y,row in enumerate(memory) for x,c in enumerate(row) if c==s] for s in 'FR'}

def evidence(v,pair,full=False):
    legal_set=legal(v);m=walks(v,pair);g,paths=strict(v,pair,SIMPLE_CAP,8)
    walk_set=[a for a in legal_set if m[a,0]>0];simple=[a for a in legal_set if g[a,0]!=0]
    j=None;cert=None;total=simple
    if full or len(simple)>1:
        j,pp,cert=joint(v,pair,JOINT_CAP,2);total=[a for a in simple if j[a,0]!=0]
    return legal_set,m,g,j,cert,walk_set,simple,total

def features(v,pair,q,e):
    allowed,m,g,j,cert,walk_set,simple,total=e
    src=importlib.import_module('results.RL90-2steps.origin.arrival-arbitration.sources');parent=src.policies()[0]
    first=parent.first;learner=parent.net.net
    _,_,_,paths,space=first.inputs(v,pair);act,_=first.predict(learner,v,pair)
    mat=[np.asarray(t).reshape(8,-1) for t in (paths,space,act)]
    scale=max(.5,float(np.asarray(q)[allowed].std()));relative=(q-max(q))/scale
    st=stations(v.memory);x,y=v.position;result={};dx,dy=v.last_move.value if v.moved else (0,0)
    qbase=int(np.argmax(q));fd=v.fuel_distance;rd=v.repair_distance or 0
    unknown=sum(row.count('?') for row in v.memory)/sum(map(len,v.memory))
    for a in allowed:
        ax,ay=MOVES[a].value;nx=x+ax;ny=y+ay
        base=[float(a==qbase),max(-8.,float(relative[a])),int(a>=4),int((ax,ay)==(-dx,-dy)),ax*dx+ay*dy,
              (pair[0]-fd) if pair[0] is not None else 0,(pair[1]-rd) if pair[1] is not None else 0,fd,rd,v.fuel-fd,2*v.health-rd,
              int(pair[0] is None),len(allowed),len(walk_set),unknown]
        for k in range(4):base += [float(m[a,k]),float(np.log(max(1e-10,m[a,k]))/8),int(m[a,k]==0)]
        for ch in ('F','R'):
            s=sorted(st[ch],key=lambda p:max(abs(x-p[0]),abs(y-p[1])))
            for xx,yy in s[:2]:
                dx0,dy0=xx-x,yy-y;d=max(abs(dx0),abs(dy0));after=max(abs(nx-xx),abs(ny-yy))
                base += [d,d-after,abs(dx0)+abs(dy0)-abs(nx-xx)-abs(ny-yy),(ax*dx0+ay*dy0)/max(1,d)]
        for t in mat:base.extend(float(z) for z in t[a]);base.extend(float(z) for z in (t[a]-t[qbase]))
        extra=[int(a in simple),int(a in total),len(simple),len(total)]
        for z in (g,j):
            if z is None:extra.extend([0.]*10);continue
            u=z[a];extra += [int(u[0]==1),int(u[0]==2),int(u[0]==0),math.log1p(u[1]),math.log1p(u[2]),u[3],
                (u[4] if u[4]>=0 else 2*fd)/max(1,fd),math.log1p(u[6]),math.log1p(u[7]),math.log1p(u[8])]
        if cert is not None and j[a,0]==1:
            mask=np.asarray([[c=='?' for c in row] for row in v.memory]);extra.append(float((mask&cert[a].astype(bool)).sum())/max(1,fd))
        else:extra.append(3.)
        result[a]=(base,extra)
    return result
