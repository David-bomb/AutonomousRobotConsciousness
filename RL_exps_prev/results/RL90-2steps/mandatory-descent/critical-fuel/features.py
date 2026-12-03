from functools import lru_cache
import numpy as np
try:
    from .common import MOVES
    from .domain import core,layouts,order,growth,station_mask
except ImportError:
    from common import MOVES
    from domain import core,layouts,order,growth,station_mask
D=[m.value for m in MOVES]
def terrain(v,dx,dy):
    x,y=v.position;h=len(v.memory);w=len(v.memory[0]);groups=np.zeros((2,3,3))
    for j in range(-4,5):
        for i in range(-4,5):
            r=max(abs(i),abs(j))
            if not r:continue
            dot=i*dx+j*dy;side=abs(i*dy-j*dx);sector=0 if dot>0 and dot>=side else 2 if dot<0 and -dot>=side else 1
            a=x+i;b=y+j;c=v.memory[b][a] if 0<=a<w and 0<=b<h else "#"
            groups[int(r>2),sector,0 if c=="#" else 1 if c=="?" else 2]+=1
    return (groups/np.maximum(1,groups.sum(2,keepdims=True))).ravel()
@lru_cache(768)
def build(v,old):
    gp,permit,leg,rev,q,xf,stats,m=core(v,old);args=layouts.evidence(v,old);raw,w,h,p,prev,goal,df,dr,_,_,fuel,health=args
    bb=order.board(raw,w,h,goal);g,tiles,legs=bb;bits=[]
    for a,(dx,dy) in enumerate(D):
        nxt=p+dx+w*dy;bits.append(station_mask(bb,p,nxt,prev,(df,dr),old,fuel,health) if leg[a] else 0)
    bits=np.array(bits,int);union=int(np.bitwise_or.reduce(bits));assert union and not union&12
    unique=union.bit_count()==1
    named=(legs[0][union.bit_length()-1] if unique else None)
    drawn,_=layouts.draw(args,12)
    if drawn:
        arr=np.frombuffer(b"".join(s for s,_ in drawn),np.uint8).reshape(len(drawn),-1)
        values=growth.readings(arr,args);values=values[growth.compatible(values,args)]
    else:values=np.empty((0,2,10),np.int32)
    data=[];named_indices=None
    for a,(dx,dy) in enumerate(D):
        nxt=p+dx+w*dy if leg[a] else p
        def relative(site):
            sx=site%w-p%w;sy=site//w-p//w;norm=max(1,abs(sx),abs(sy))
            return [(sx*dx+sy*dy)/norm,abs(sx*dy-sy*dx)/norm,max(abs(sx),abs(sy))/32.]
        prior=(q[a]-q[leg].max())/max(.5,q[leg].std())
        feats=[*np.clip(xf[a],-15,15),*stats[a],gp[a],np.clip(prior,-8,0),float(a==int(q.argmax())),float(a==rev),
             0 if old[0] is None else old[0]-df,0 if old[1] is None else old[1]-dr,fuel-df,df/24,dr/40,health/80,
             np.clip((2*health-1-2*df-dr)/35,-2,2),float(permit[a]),float(leg.sum())/8,
             (len(g[nxt])-len(g[p]))/8,len(g[nxt])/8,*relative(goal),*terrain(v,dx,dy)]
        for group in legs:
            dist=sorted((field[nxt],field[p],site) for site,field,_ in group)
            for nd,cd,site in dist:
                feats.extend([np.clip(nd-cd,-2,2),min(48,nd)/32,*relative(site)])
        lo=len(feats)
        feats.extend([float(unique),float(bits[a].bit_count()==1),*([*relative(named[0]),np.clip(named[1][nxt]-named[1][p],-2,2)]
                      if named else [0,0,0,0])]);named_indices=list(range(lo,len(feats)))
        if len(values):
            f=values[:,0,2+a];r=values[:,1,2+a];feats.extend([len(values)/12,(f==-1).mean(),(f==0).mean(),(r==-1).mean(),((f==-1)&(r==-1)).mean()])
        else:feats.extend([0,.5,.33,.5,.25])
        data.append(feats)
    arr=np.asarray(data,np.float32);assert np.isfinite(arr).all()
    return arr,gp.astype(np.float32),permit,leg,rev,q,named_indices,len(values)
