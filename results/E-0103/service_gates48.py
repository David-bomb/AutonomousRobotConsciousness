"""Влияние углов по состоянию уже имеющихся ReLU. На заезде меняется только матрица весов."""
from pathlib import Path
from unittest.mock import patch
import sys
import torch
from protocol import HERE,course,digest,read,SEED
import service_radial47 as base
import service_subspace47 as common
from service_credit48 import load,SOURCE,BANK
from service_radial47 import score as prefix
from service_symmetry47 import design as symmetry,COLUMNS as WINDOW

OUT=HERE/"gates48"
PREVIOUS="lesson48"
STEPS=(8,32,128)
LR=.001
TEMP=.05
RIDGE=.0001
COLUMNS=WINDOW+[546,547]+list(range(615,623))
CONTEXTS=("all","first","junction","service","exit","open")
ARMS=dict(mean=15,uniform=15,junction=15,start=15,service=15,departure=7,open=15,split=45)
BASIS={}
def score(q,*data):
    return prefix(q,*data,temp=TEMP)

def contexts(x):
    first=x[:,623]>0
    nearby=x[:,WINDOW[8:]].sum(1)>0
    on=x[:,585:587].sum(1)>0
    ordinary=~(nearby|on|first)
    multi=x[:,WINDOW[:8]].sum(1)<=5
    return dict(all=torch.ones_like(first),first=first,junction=multi,service=nearby|on,exit=on,open=ordinary)

def ridge(net,x,h):
    m=(h>0).double()
    w=net.head[2].weight.double()
    gram=(m.T@m/len(m))*(w.T@w)
    mat=gram+RIDGE*torch.eye(len(gram),dtype=gram.dtype)
    result={}
    checks={}
    for name,I in contexts(x).items():
        target=m[I].sum(0)[:,None]*w.T/len(m)
        P=torch.linalg.solve(mat,target)
        assert torch.allclose(mat@P,target,atol=1.e-10) and torch.isfinite(P).all()
        objective=float(((gram@P)*P).sum()-2*(target*P).sum()+8*I.double().mean())
        assert 0<objective<8*float(I.double().mean())
        checks[name]=dict(n=int(I.sum()),fraction_explained=1-objective/(8*float(I.double().mean())))
        result[name]=P.float()
    return result,checks

def design(arm):
    return BASIS[arm]

def init(net,x):
    h,mean=base.basis(net,x)
    projects,checks=ridge(net,x,h)
    basis=torch.zeros(8,len(COLUMNS),15)
    basis[:,:24]=symmetry("angle")
    aim=torch.zeros(8,len(COLUMNS),7)
    v=torch.tensor([m.value for m in base.MOVES],dtype=torch.float32)
    unit=torch.nn.functional.normalize(v,dim=1)
    aim[:4,24:26,0]=unit[:4]
    aim[4:,24:26,1]=unit[4:]
    aim[:,26:,2:]=basis[:,:8,:5]
    def merge(P,B):
        return torch.einsum("ha,ack->hck",P,B)
    BASIS.clear()
    BASIS["mean"]=merge(mean,basis)
    for k,target in (("uniform","all"),("junction","junction"),("start","first"),("service","service"),("open","open")):
        BASIS[k]=merge(projects[target],basis)
    BASIS["departure"]=merge(projects["exit"],aim)
    BASIS["split"]=torch.cat([BASIS[k] for k in ("open","service","start")],dim=2)
    assert set(BASIS)==set(ARMS)
    return h,checks

def delta_from(project,D,gain):
    return D@gain

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f) for f in ("service_near48.py","service_credit48.py","service_symmetry47.py","service_radial47.py",
             "service_subspace47.py","night.py","objectives.py","pooled_groups.py","service_head_training.py")},
        base=digest(HERE/"credit48/registration.json"),bank=digest(BANK/"result.json"),arms=ARMS,steps=STEPS,lr=LR,prepare_temperature=TEMP,
        train=digest(base.FOLDER/"train.json"),held=digest(base.FOLDER/"probe.json"),
        columns=COLUMNS,online_columns=base.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        ridge=RIDGE,contexts=CONTEXTS,design="Phase 146 full train rewards, 376 original wins and 221 recoverable failures. Project angular logits on ReLU sensitivities of the frozen head. Compare mean activation pseudoinverse against ridge over all states and selected public contexts, plus joint fit. Junction denotes >=3 non-wall neighbours in the 3x3 observation, irrespective of legality. Only trainable gains, folded into the actual first linear layer with unchanged forward. No context or manually set bias at inference. Direct and best by native/d32/d16/earlier per treatment plus best by dev/stage/earlier; continue with GRPO and repeat direct vs best at >=48. Verify cutoff 50.")
    course.register(OUT/"registration.json",spec)

def verify():
    torch.set_num_threads(1)
    z,data=load()
    x=z["head"]
    net=base.policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    h,context=init(net,x)
    original=net.head(x)
    assert torch.equal(original.argmax(1),z["action"])
    assert torch.equal(contexts(x)["first"],z["step"]==0)
    assert len(set(COLUMNS))==len(COLUMNS)==34
    checks={}
    for arm,k in ARMS.items():
        D=design(arm)
        assert D.shape==(128,len(COLUMNS),k) and torch.isfinite(D).all()
        assert torch.linalg.matrix_rank(D.reshape(-1,k).double(),atol=1.e-5)==k
        gain=torch.zeros(k,requires_grad=True)
        opt=torch.optim.Adam([gain],lr=LR)
        q=base.change(x,h,net,delta_from(None,D,gain))
        assert torch.allclose(q,original,atol=2.e-5)
        loss=-score(q,*data)
        assert 0< -float(loss.detach())<1
        loss.backward()
        torch.nn.utils.clip_grad_norm_([gain],1.,error_if_nonfinite=True)
        opt.step()
        delta=delta_from(None,D,gain.detach())
        copy=base.policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
        copy.head[0].weight[:,COLUMNS]+=delta
        assert torch.allclose(base.change(x,h,net,delta),copy.head(x),atol=2.e-5)
        with patch.object(base.window,"COLUMNS",COLUMNS):
            checks[arm]=base.window.diff(base.state(SOURCE),copy.state_dict())
        assert 0<checks[arm]<=128*len(COLUMNS)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=checks,views=len(x),
        initial=float(-loss.detach()),folded=True,contexts=context))
    print(read(OUT/"check.json"),flush=True)

nominate0=common.nominate
def nominate():
    z,_=load()
    h,context=init(base.policy(SOURCE/"weights.pt","cpu").requires_grad_(False),z["head"])
    assert context==read(OUT/"check.json")["contexts"]
    nominate0()

if __name__=="__main__":
    with patch.object(base,"SOURCE",SOURCE),patch.object(common,"SOURCE",SOURCE),patch.object(common,"check",verify),patch.object(common,"nominate",nominate),patch.object(base,"delta_from",delta_from):
        common.run(sys.modules[__name__])
