"""Recover the generator's initial requested service from the current stocks and revealed area."""
import numpy as np

def public_vector(f,h,known,first):
    lower=max(0,int(np.ceil((known-13)/5)))
    upper=0 if first else min(99-int(f),2*(99-int(h))+1)
    elapsed=np.arange(lower,max(lower,upper)+1)
    f0=f+elapsed;h0=h+elapsed//2
    # The generator assigns the short resource as a station distance 4..27 plus margin 0..8.
    # The other initial resource exceeds it by an interstation leg and margin difference, at least 3.
    could_f=(f0>=4)&(f0<=35)&(h0-f0>=3)&(h0-f0<=55)
    could_r=(h0>=4)&(h0<=35)&(f0-h0>=3)&(f0-h0<=55)
    guess=max(lower,(known-12)/2.2)
    weights=np.exp(-abs(elapsed-guess)/(3+.3*guess))
    zf=weights@could_f;zr=weights@could_r
    return np.array([f,h,2*h-f,h-f,lower,guess,h-f-.5*guess,np.log((.1+zf)/(.1+zr)),
                     float(zf>0),float(zr>0),float(first)],dtype=float)

def training_data(fit_records,lookup):
    deltas=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
    x=[];y=[];groups=[]
    for r in fit_records:
        row=lookup[r["name"]];grid=row["grid"]
        px,py=next((xx,yy) for yy,line in enumerate(grid) for xx,c in enumerate(line) if c=="A")
        cells={(xx,yy) for yy,line in enumerate(grid) for xx,c in enumerate(line) if c in "FR"}
        label=int(row["health"]>row["fuel"])
        first=r["natural"]["first"]
        stop=first[0] if first else len(r["natural"]["actions"])
        for t,a in enumerate(r["natural"]["actions"][:stop]):
            for yy in range(py-1,py+2):
                for xx in range(px-1,px+2):
                    cells.add((xx,yy))
            x.append(public_vector(row["fuel"]-t,row["health"]-t//2,len(cells),t==0))
            y.append(label);groups.append(r["geometry"])
            dx,dy=deltas[int(a)];px+=dx;py+=dy
    return np.asarray(x),np.asarray(y),np.asarray(groups)

def train(x,y,groups):
    mu=x.mean(0);sd=np.maximum(.20,x.std(0));z=np.column_stack((np.ones(len(x)),np.clip((x-mu)/sd,-5,5)))
    _,idx,n=np.unique(groups,return_inverse=True,return_counts=True)
    w=1/n[idx];w/=w.mean()
    theta=np.zeros(z.shape[1])
    for _ in range(25):
        prob=1/(1+np.exp(-np.clip(z@theta,-28,28)))
        curvature=w*prob*(1-prob)
        delta=np.linalg.solve((z.T*curvature)@z+np.eye(z.shape[1])*2,z.T@(w*(y-prob))-2*theta)
        theta+=delta
        if max(abs(delta))<1e-6:break
    return dict(mu=mu.tolist(),sd=sd.tolist(),theta=theta.tolist())

def probabilities(x,model):
    z=np.clip((x-model["mu"])/model["sd"],-5,5)
    eta=z@model["theta"][1:]+model["theta"][0]
    return 1/(1+np.exp(-np.clip(eta,-28,28)))

def additions(features,names,model):
    value=lambda k:features[names.index(k)]
    v=public_vector(value("fuel"),value("wear"),value("known"),value("first-view"))
    prob=float(probabilities(v,model))
    f=value("F0-gain");r=value("R0-gain")
    return [prob,abs(prob-.5),f*prob+r*(1-prob),(f-r)*(prob-.5),
            (value("F1-gain")-value("R1-gain"))*(prob-.5),prob*value("opening"),prob*value("margin")]
