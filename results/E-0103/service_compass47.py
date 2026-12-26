"""Координатные направления по фактическим исходам замен на train47."""
from pathlib import Path
import sys
import torch
from protocol import HERE,course,digest,read,SEED
import service_radial47 as base
from service_radial47 import score
from service_credit47 import load
from service_symmetry47 import design as symmetry,COLUMNS as WINDOW
import service_subspace47

OUT=HERE/"compass47"
PREVIOUS="credit47"
STEPS=(8,32,128)
LR=.001
COLUMNS=[544,545,546,547,624,625,626]+WINDOW
TERMS={"unit":1,"raw":1,"separate":2,"cross":2,"center":1,"window":15,"stations":10}
SETS={"unit":["unit"],"raw":["raw"],"separate":["separate"],"cross":["separate","cross"],
      "center":["unit","center"],"stations":["unit","stations"],"window":["unit","window"]}
ARMS={name:sum(TERMS[s] for s in kinds) for name,kinds in SETS.items()}

def design(arm):
    v=torch.tensor([m.value for m in base.MOVES],dtype=torch.float32)
    unit=torch.nn.functional.normalize(v,dim=1)
    assert torch.equal((v.square().sum(1)==1),torch.arange(8)<4)
    d=torch.zeros(8,len(COLUMNS),ARMS[arm])
    j=0
    for term in SETS[arm]:
        n=TERMS[term]
        if term=="unit":d[:,2:4,j]=unit
        elif term=="raw":d[:,2:4,j]=v
        elif term=="center":
            d[:,:2,j]=-unit
            d[:,4:7,j]=.5*unit.sum(1,keepdim=True)
        elif term in ("separate","cross"):
            u=unit if term=="separate" else torch.stack([-unit[:,1],unit[:,0]],1)
            d[:4,2:4,j]=u[:4]
            d[4:,2:4,j+1]=u[4:]
        elif term=="window":d[:,7:,j:j+n]=symmetry("angle")
        elif term=="stations":d[:,15:,j:j+n]=symmetry("angle")[:,8:,5:]
        else: raise ValueError(term)
        j+=n
    return d

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(base.SOURCE/"weights.pt"),
        code={f:digest(HERE/f) for f in ("service_near47.py","service_credit47.py","service_symmetry47.py","service_radial47.py","service_subspace47.py")},
        base=digest(HERE/"credit47/registration.json"),bank=digest(HERE/"near47/result.json"),diagnostic=digest(HERE/"near47-analysis/result.json"),
        arms=ARMS,sets=SETS,steps=STEPS,lr=LR,prepare_temperature=base.TEMP,
        train=digest(base.FOLDER/"train.json"),held=digest(base.FOLDER/"probe.json"),
        columns=COLUMNS,online_columns=base.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        design="Use all train47 rewards including alternatives on winners. Compare normalized and raw directions, a separate coefficient for diagonal moves, perpendicular components and an additional bearing to map center, as well as goal with station and window angular terms. No manual preference or direction labels. Fit all coefficients from zero via measured returns, as for bothmid of phase 141. Same evaluation and GRPO online as phase 138.")
    course.register(OUT/"registration.json",spec)

if __name__=="__main__":service_subspace47.run(sys.modules[__name__])
