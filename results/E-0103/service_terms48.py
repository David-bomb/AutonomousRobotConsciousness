"""Из 48 разделить влияние типа станции, стены, направления цели и предыдущей команды."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_radial47 as base
import service_subspace47 as common
from service_credit48 import load,SOURCE,BANK
from service_radial47 import score as prefix
from service_symmetry47 import design as symmetry,COLUMNS as WINDOW

OUT=HERE/"terms48"
PREVIOUS="credit48"
STEPS=(8,32,128)
LR=.001
TEMP=.05
COLUMNS=WINDOW+[546,547]+list(range(615,623))
WIDTH={"wall":5,"fuel":5,"repair":5,"shared":5,"goal":2,"turn":5,"grid":30}
SETS={"wall":["wall"],"fuel":["fuel"],"repair":["repair"],"station":["fuel","repair"],"shared":["wall","shared"],
      "goal":["wall","fuel","repair","goal"],"turn":["wall","fuel","repair","turn"],"grid":["grid"]}
ARMS={name:sum(WIDTH[s] for s in kinds) for name,kinds in SETS.items()}

def score(q,*data):
    return prefix(q,*data,temp=TEMP)

def design(arm):
    v=torch.tensor([m.value for m in base.MOVES],dtype=torch.float32)
    unit=torch.nn.functional.normalize(v,dim=1)
    angular=symmetry("angle")[:,:8,:5]
    d=torch.zeros(8,len(COLUMNS),ARMS[arm])
    j=0
    for term in SETS[arm]:
        n=WIDTH[term]
        if term=="goal":
            d[:4,24:26,j]=unit[:4]
            d[4:,24:26,j+1]=unit[4:]
        elif term=="turn":d[:,26:,j:j+n]=angular
        elif term=="grid":d[:,:24,j:j+n]=symmetry("grid")
        elif term=="shared":
            d[:,8:16,j:j+n]=angular
            d[:,16:24,j:j+n]=angular
        else:
            c=8*("wall","fuel","repair").index(term)
            d[:,c:c+8,j:j+n]=angular
        j+=n
    return d

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f) for f in ("service_near48.py","service_credit48.py","service_symmetry47.py","service_radial47.py","service_subspace47.py")},
        base=digest(HERE/"credit48/registration.json"),bank=digest(BANK/"result.json"),arms=ARMS,sets=SETS,steps=STEPS,lr=LR,prepare_temperature=TEMP,
        train=digest(base.FOLDER/"train.json"),held=digest(base.FOLDER/"probe.json"),
        columns=COLUMNS,online_columns=base.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        design="Same all-alternative train48 failure data as widet050 in 146. Test walls, fuel and repairs separately, then jointly, with tied F/R coefficients, additional relative goal or turn, or separate axial and diagonal. No changes to online GRPO from phase 146. Repeat both sources with next seed if >=48.")
    course.register(OUT/"registration.json",spec)

def verify():
    torch.set_num_threads(1)
    z,data=load()
    x=z["head"]
    net=base.policy(base.SOURCE/"weights.pt","cpu").requires_grad_(False)
    h,project=base.basis(net,x)
    assert len(set(COLUMNS))==len(COLUMNS) and all(0<=c<627 for c in COLUMNS)
    assert read(base.SOURCE/"dev-native-cpu-replay.json")["dev"]==48
    for k,v in base.state(base.TEACHER).items():
        if k.startswith("layers."):assert torch.equal(v,net.state_dict()[k])
    original=net.head(x)
    checks={}
    assert torch.equal(original.argmax(1),z["action"])
    for arm,k in ARMS.items():
        idx=design(arm)
        assert idx.shape==(8,len(COLUMNS),k) and torch.isfinite(idx).all()
        assert torch.linalg.matrix_rank(idx.reshape(-1,k).double(),atol=1.e-5)==k
        gain=torch.zeros(k,requires_grad=True)
        opt=torch.optim.Adam([gain],lr=base.LR)
        q=base.change(x,h,net,base.delta_from(project,idx,gain))
        assert torch.allclose(q,original,atol=2.e-5)
        loss=-base.score(q,*data)
        assert 0< -float(loss.detach())<1
        loss.backward()
        opt.step()
        delta=base.delta_from(project,idx,gain.detach())
        copy=base.policy(base.SOURCE/"weights.pt","cpu").requires_grad_(False)
        copy.head[0].weight[:,COLUMNS]+=delta
        pred=copy.head(x)
        assert torch.allclose(base.change(x,h,net,delta),pred,atol=1.e-5)
        assert not delta[:,idx.abs().sum((0,2))==0].any()
        with patch.object(base.window,"COLUMNS",COLUMNS):
            checks[arm]=base.window.diff(base.state(base.SOURCE),copy.state_dict())
        assert 0<checks[arm]<=128*len(COLUMNS)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=checks,views=len(x),
        initial=float(-loss.detach()),folded=True,all_unselected_columns_unchanged=True))
    print(read(OUT/"check.json"),flush=True)



if __name__=="__main__":
    with patch.object(base,"SOURCE",SOURCE),patch.object(common,"SOURCE",SOURCE),patch.object(common,"check",verify):
        common.run(sys.modules[__name__])
