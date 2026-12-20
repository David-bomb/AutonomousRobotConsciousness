"""Восстановимость признаков открытой агентом памяти из 32 локальных выходов свёртки."""
from pathlib import Path
import numpy as np
import torch

from service_near47 import inputs,SOURCE,BANK,FOLDER
from protocol import HERE,course,read,digest
from policy_impl import MOVES

OUT=HERE/"sight47"
TERMS=("unknown2","unknown3","unknown4","unknown5","edge","wall2","floor2","border2","station2")
L2=.01
def scan(v):
    x,y=v.position
    h=len(v.memory)
    w=len(v.memory[0])
    def at(dx,dy):
        return v.memory[y+dy][x+dx] if 0<=x+dx<w and 0<=y+dy<h else "!"
    result=[]
    for move in MOVES:
        dx,dy=move.value
        cells=[at(i*dx,i*dy) for i in (2,3,4,5)]
        edge=[at(dx+a,dy+b)=="?" for a in range(-1,2) for b in range(-1,2) if max(abs(dx+a),abs(dy+b))==2]
        result.append([*(int(c=="?") for c in cells),sum(edge)/len(edge),cells[0]=="#",cells[0]==".",cells[0]=="!",cells[0] in "FR"])
    return result

def project(x,y,train):
    x=x.double()
    y=y.double()
    mean=x[train].mean(0)
    scale=x[train].std(0).clamp(min=1e-6)
    u=(x-mean)/scale
    # Relative directions only. Output axes are independent of ties between actions.
    v=y-y.mean(1,keepdim=True)
    offset=v[train].mean(0)
    v=v-offset
    a,b=u[train],v[train]
    cov=a.T@a/len(a)
    coef=torch.linalg.solve(cov+L2*torch.eye(len(cov),device=x.device,dtype=x.dtype),a.T@b/len(a))
    pred=u@coef
    variance=pred[train].square().mean().sqrt().clamp(min=1.e-6)
    w=coef/scale[:,None]/variance
    bias=-mean@w
    assert torch.allclose(x@w+bias,pred/variance,atol=1.e-8)
    return w,bias,pred,v

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    rows,tapes,z,_=inputs()
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(SOURCE/"weights.pt"),train=digest(FOLDER/"train.json"),
        baseline=digest(BANK/"result.json"),inputs=digest(HERE/"service_near47.py"),terms=TERMS,penalty=L2,
        design="Read only BlindView.memory and position along the 960 frozen train47 trajectories before first repeated public state. Measure directional information by standardized linear regression on the CNN vector at agent on CUDA. Diagnostic split of train by parent index modulo 5. Retain all-train coefficients as parameter directions only. No weights or policy behavior changed. No hidden map cells, service levels, shortest routes, labels or validation samples."))
    f=OUT/"memory.npy"
    if not f.exists():
        observed=[]
        for i,(row,tape) in enumerate(zip(rows,tapes,strict=True)):
            if (HERE/"verified-target.json").exists():return
            sim=course.CourseRide(row)
            seen=set()
            for j,c in enumerate(tape["commands"]):
                v=sim.view()
                if v in seen:break
                seen.add(v)
                k=len(observed)
                assert z["index"][k]==i and z["step"][k]==j and z["action"][k]==int(c)
                observed.append(scan(v))
                assert sim.step(int(c))[1]==(j+1==tape["steps"])
        assert len(observed)==42458
        tmp=OUT/"memory-writing.npy"
        np.save(tmp,np.array(observed,dtype=np.float32))
        tmp.replace(f)
    values=torch.tensor(np.load(f,allow_pickle=False),device="cuda")
    assert values.shape==(42458,8,len(TERMS))
    x=torch.tensor(z["head"][:,512:544],device="cuda")
    mask=torch.tensor(z["index"]%5!=0,device="cuda")
    terms={}
    for i,name in enumerate(TERMS):
        y=values[:,:,i]
        _,_,pred,v=project(x,y,mask)
        r2=1-((pred[~mask]-v[~mask])**2).sum()/v[~mask].square().sum()
        w,bias,_,_=project(x,y,torch.ones_like(mask))
        assert torch.isfinite(r2)
        terms[name]=dict(r2=float(r2),frequency=float(y.mean()),coef=w.tolist(),bias=bias.tolist())
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),values=digest(f),terms=terms,train=int(mask.sum()),hold=int((~mask).sum())))
    print({k:round(rec["r2"],4) for k,rec in terms.items()},flush=True)

if __name__=="__main__":main()
