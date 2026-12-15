"""Сколько независимых направлений поправки первого хода нужно для переноса."""
from pathlib import Path
import torch

from protocol import HERE, SEED, digest, course, read
from service_startbasis49 import (COLUMNS, PRIOR, STRENGTHS, RIDGE, data, center, register_design,
    preflight, prove, nominate_models, dispatch)

OUT=HERE/"startrank49"
PREVIOUS="startweight49"
RANKS=(1,2,4,6)
MODES=("matrix","response")
DESCRIPTION=("Truncate the existing phase 215 centered 71 by 8 projection on the right, using the "
    "leading singular directions of either its coefficient matrix or its predicted displacements on "
    "768 train starts only. Compare ranks 1,2,4,6 with original (numerical rank 7), using 75 or 100 "
    "percent transfer and original phase 176 control. Keep the validation scores separate from the fit. "
    "All prepared networks to GRPO G4 on column 623 only. Repeat above 48 with reference at seed 95003. "
    "Stop at verified 50.")


def register():
    register_design(OUT,Path(__file__),["service_startbasis49"],DESCRIPTION,
        dict(ranks=RANKS,modes=MODES,ridge=RIDGE,strengths=STRENGTHS))


def solutions(x,coef):
    result=dict(full=coef)
    info={}
    for mode in MODES:
        matrix=coef.double() if mode=="matrix" else x.double()@coef.double()
        _,s,vt=torch.linalg.svd(matrix,full_matrices=False)
        assert s[6]>s[0]*1.e-5 and s[7]<s[0]*1.e-5
        info[mode]=dict(s=s.tolist(),shares=(s.square().cumsum(0)/s.square().sum()).tolist())
        for n in RANKS:
            projector=vt[:n].T@vt[:n]
            approx=coef.double()@projector
            check=approx if mode=="matrix" else x.double()@approx
            assert torch.allclose(projector@projector,projector,rtol=0.,atol=1.e-9)
            assert torch.allclose((matrix-check).square().sum(),s[n:].square().sum(),atol=1.e-9,rtol=1.e-7)
            result[mode+str(n)+"r"]=approx.float()
    return result,info


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    z=data("cpu")
    g=torch.Generator().manual_seed(SEED)
    x=torch.randn(768,71,generator=g)
    coef=center(.02*torch.randn(71,8,generator=g))
    options,info=solutions(x,coef)
    checks={}
    for name,w in options.items():
        _,m=prove(z,w,1.)
        assert m["later_diff"]==0
        checks[name]=dict(rank=int(torch.linalg.matrix_rank(w,rtol=1.e-5)),later=m["later_diff"])
    for mode in MODES:
        assert [checks[mode+str(n)+"r"]["rank"]for n in RANKS]==list(RANKS)
    register()
    preflight(z,OUT,checks)


@torch.inference_mode()
def nominate():
    z=data("cuda")
    x=z["x"][z["fit"]][:,COLUMNS]
    assert x.is_cuda and len(x)==768
    coef=x.new_tensor(read(PRIOR/"solution.json")["coefs"]["local"])
    candidates,info=solutions(x,coef)
    course.register(OUT/"spectra.json",dict(registration=digest(OUT/"registration.json"),values=info))
    controls={"full"+str(i):PRIOR/f"local{i}"/"0" for i in STRENGTHS}
    nominate_models(OUT,z,candidates,STRENGTHS,controls)


if __name__=="__main__":
    dispatch(OUT,PREVIOUS,register,nominate,check)
