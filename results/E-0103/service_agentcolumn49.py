"""Изменения связей 32 каналов памяти в позиции агента с первым линейным слоем."""
from pathlib import Path
import torch

from protocol import HERE, course, digest
from service_scalarcolumn49 import dispatch, register_design, exact, prior

OUT=HERE/"agentcolumn49"
PREVIOUS="scalarcolumn49"
COLUMNS=list(range(512,544))
TOP=8
SIZES=(2,4,8,16)
DESCRIPTION=("Screen a signed incoming weight for each of the 32 CNN outputs at the agent position. "
    "Same training-only first-deviation estimate and protected or unconstrained modes as 220 and 238. "
    "Rank each channel by actual full-matrix response on the 768 native train slice, no ranking by held results. "
    "Keep the best 8 channels individually and add candidates in that order if they improve the joint objective, "
    "checking the full 44680-state matrix at every addition. Retain up to 16 additions with intermediate "
    "checkpoints 2,4,8. Require all previous fit-winning actions unchanged in protected mode. One network per "
    "evaluation. No changes to convolutions. Continue every distinct model by GRPO on service columns. Second "
    "seed with direct reference above 48. Stop at verified 50.")


def register():
    register_design(OUT,Path(__file__),["service_scalarcolumn49"],COLUMNS,
        dict(solo=TOP,sizes=SIZES,encoder=digest(HERE.parent/"E-0094/policy_impl.py")),DESCRIPTION)


def choose(z,screens):
    local=z["x"][:,COLUMNS]
    assert local.size(1)==32 and torch.isfinite(local).all()and local.min()>=0
    proposed={"direct":[]}
    logs={}
    for mode in prior.MODES:
        raw=[screens[c][mode]for c in COLUMNS if screens[c][mode]]
        rank=[(exact(z,[v]),v)for v in raw]
        rank.sort(key=lambda t:(t[0][:4],-abs(t[1][2])),reverse=True)
        for v,(c,unit,delta) in rank[:TOP]:
            assert mode=="free"or v[5]==0
            proposed[f"{mode}chan{c-512}"]=[[c,unit,delta]]
        value=exact(z,[])
        picked=[]
        progress=[]
        for _,entry in rank:
            next_set=picked+[entry]
            score=exact(z,next_set)
            accept=score[:4]>value[:4]and (mode=="free"or score[5]==0)
            progress.append(dict(entry=entry,score=score,accept=accept))
            if accept:
                value=score
                picked=next_set
                if len(picked)in SIZES:proposed[f"{mode}join{len(picked)}"]=picked
            if len(picked)==max(SIZES):break
        if len(picked)>1:proposed[f"{mode}join{len(picked)}"]=picked
        logs[mode]=dict(singles=rank,attempts=progress,accepted=picked,final=value)
    course.register(OUT/"selection.json",dict(registration=digest(OUT/"registration.json"),modes=logs))
    return proposed


if __name__=="__main__":
    dispatch(OUT,PREVIOUS,register,COLUMNS,choose)
