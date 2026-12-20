"""Проекция обновления по направлениям памяти. При поездке остаётся один Navigator."""
from pathlib import Path
import sys
import torch
from protocol import HERE,course,digest,read,SEED
import service_radial47 as base
from service_radial47 import score,load
from service_sight47 import OUT as BANK
import service_subspace47

OUT=HERE/"edge47"
PREVIOUS="symmetry47"
SETS={"edge":["edge"],"near":["unknown2"],"far":["unknown4"],"line":["unknown2","unknown3","unknown4","unknown5"],
      "floor":["floor2"],"wall":["wall2"],"joint":["edge","floor2","wall2","border2"]}
ARMS={name:4*len(terms) for name,terms in SETS.items()}
STEPS=(8,32,128)
LR=.001
COLUMNS=list(range(512,544))+[624,625,626]

def design(arm):
    result=read(BANK/"result.json")
    assert result["registration"]==digest(BANK/"registration.json")
    assert read(BANK/"registration.json")["actor"]==digest(base.SOURCE/"weights.pt")
    v=torch.tensor([m.value for m in base.MOVES],dtype=torch.float64)
    unit=torch.nn.functional.normalize(v,dim=1)
    angle=((unit@unit.T).clamp(-1,1).acos()*4/torch.pi).round().long()
    radial=torch.nn.functional.one_hot(angle,num_classes=5).float()[:,:,:4]
    # The displacement flags are one-hot, so the offset contributes exactly once.
    parts=[]
    for name in SETS[arm]:
        p=result["terms"][name]
        coeff=torch.tensor(p["coef"]+[p["bias"]]*3)
        assert coeff.shape==(35,8) and coeff.sum(1).abs().max()<1.e-5
        parts.append(torch.einsum("ijk,nj->ink",radial,coeff))
    return torch.cat(parts,dim=2)

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(base.SOURCE/"weights.pt"),
        code=digest(HERE/"service_radial47.py"),common=digest(HERE/"service_subspace47.py"),base=digest(HERE/"radial47/registration.json"),
        bank=digest(BANK/"result.json"),arms=ARMS,sets=SETS,steps=STEPS,lr=LR,prepare_temperature=base.TEMP,
        teacher=digest(base.TEACHER/"weights.pt"),train=digest(base.FOLDER/"train.json"),held=digest(base.FOLDER/"probe.json"),
        columns=COLUMNS,online_columns=base.ONLINE_COLS,T=.25,G=4,starts=16,online=base.ONLINE,online_lr=.000025,epochs=2,
        design="Same preparation, prefix objective, selection and online GRPO as phase 138. Project weights onto relative angular bases from training-only public memory regression, all gains initialized to zero. Four angular contrasts against opposite per term. Fold centered offsets into three mutually exclusive displacement columns. Original network, ordinary greedy inference, zero extra input.")
    course.register(OUT/"registration.json",spec)

if __name__=="__main__":service_subspace47.run(sys.modules[__name__])
