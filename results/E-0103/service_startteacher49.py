"""Перенос стартовых оценок с разных этапов обратного порядка уроков фазы 181."""
from pathlib import Path
import torch

from protocol import HERE, SEED, digest, read
from service_radial47 import policy
from service_startbasis49 import (COLUMNS, PRIOR, TEACHER, STRENGTHS, RIDGE, data, center, register_design,
    preflight, prove, ridge, nominate_models, dispatch)

OUT=HERE/"startteacher49"
PREVIOUS="startreturn49"
ROOT=HERE/"skillorder48"
DEPTHS=(64,128,256)
SOURCES={k+str(n):ROOT/(k+"reverse")/str(n)for k in ("local","out")for n in DEPTHS}
BLENDS={"pair"+str(n):("local"+str(n),"out"+str(n))for n in DEPTHS}
DESCRIPTION=("Use the same phase 181 reverse curriculum, varying the donor layer (local or output) and the "
    "number of preparation updates (64,128,256). Include their paired mean logits at each step. "
    "Estimate the 71 by 8 projection on the same 768 native train starts as phase 215 with ridge .1. "
    "Assess at 75 and 100 percent transfer, direct control and both phase 215 anchors. The common "
    "teacher_agreement metric always uses local128 as the reference. All 19 networks to GRPO on column "
    "623 only, repeat above 48 with reference and stop at verified 50. One agent per assessment.")


def register():
    assert SOURCES["local128"]==TEACHER
    assert read(ROOT/"complete.json")["registration"]==digest(ROOT/"registration.json")
    weights={name:digest(path/"weights.pt")for name,path in SOURCES.items()}
    for name,p in SOURCES.items():
        assert read(p/"summary.json")["weights"]==weights[name]
    register_design(OUT,Path(__file__),["service_startbasis49"],DESCRIPTION,
        dict(donors=weights,blends=BLENDS,depths=DEPTHS,phase=digest(ROOT/"complete.json"),
             ridge=RIDGE,strengths=STRENGTHS))


def teacher_logits(z):
    x=z["x"][z["fit"]]
    result={}
    for name,path in SOURCES.items():
        model=policy(path/"weights.pt",x.device).requires_grad_(False)
        changed={k for k,t in model.state_dict().items()if not torch.equal(t,z["actor"].state_dict()[k])}
        assert changed and all(k.startswith("head.")for k in changed)
        result[name]=model.head(z["x"])[z["fit"]]
    for name,(a,b)in BLENDS.items():
        result[name]=.5*(result[a]+result[b])
    assert torch.allclose(result["local128"],z["desired"][z["fit"]],rtol=0.,atol=2.e-5)
    assert len(result)==9 and all(v.shape==(768,8)and torch.isfinite(v).all()for v in result.values())
    return result


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    z=data("cpu")
    scores=teacher_logits(z)
    g=torch.Generator().manual_seed(SEED)
    x=torch.randn(180,71,generator=g)
    y={k:.05*torch.randn(180,8,generator=g)for k in SOURCES}
    coefs={k:ridge(x,v)for k,v in y.items()}
    for k,(a,b)in BLENDS.items():
        coefs[k]=ridge(x,.5*(y[a]+y[b]))
        assert torch.allclose(coefs[k],.5*(coefs[a]+coefs[b]),rtol=0.,atol=2.e-7)
    checks={}
    for name,p in coefs.items():
        _,m=prove(z,p,1.)
        assert m["later_diff"]==0
        checks[name]=dict(compared=len(scores[name]),later=m["later_diff"])
    register()
    preflight(z,OUT,checks)


@torch.inference_mode()
def nominate():
    z=data("cuda")
    scores=teacher_logits(z)
    x=z["x"][z["fit"]]
    h=z["q"][z["fit"]]
    xlocal=x[:,COLUMNS]
    options={k:ridge(xlocal,center(q-h))for k,q in scores.items()}
    old=x.new_tensor(read(PRIOR/"solution.json")["coefs"]["local"])
    assert torch.allclose(options["local128"],old,atol=2.e-6,rtol=0.)
    for name,(a,b)in BLENDS.items():
        assert torch.allclose(options[name],.5*(options[a]+options[b]),atol=2.e-5,rtol=0.)
    controls={"local128"+str(i):PRIOR/f"local{i}"/"0" for i in STRENGTHS}
    nominate_models(OUT,z,options,STRENGTHS,controls)


if __name__=="__main__":
    dispatch(OUT,PREVIOUS,register,nominate,check)
