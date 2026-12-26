"""Влияние известных удач и потерь учителя на регрессию первого хода."""
from pathlib import Path
import torch

from protocol import HERE, SEED, digest, read
from service_startbasis49 import (ACTOR, TEACHER, COLUMNS, DATA, TAG, PRIOR, STRENGTHS, RIDGE,
    data, center, ridge, register_design, prove, preflight, nominate_models, dispatch)

OUT=HERE/"startweight49"
PREVIOUS="startbasis49"
BANK=HERE/"start-rescue49"
# Training weights of gains and losses; residual multiplier on the losses.
ARMS=dict(full=(1,1,1.),skip=(1,0,1.),half=(1,1,.5),guard=(1,1,0.),guardx=(1,4,0.),
          gain=(4,1,1.),gainskip=(4,0,1.),gainhalf=(4,1,.5),gainguard=(4,1,0.),balanced=(4,4,0.))
DESCRIPTION=("From phase 215 retain ridge .1 and all 71 local inputs. On native train only, use the "
    "observed reward of the 181 first command followed by 176. Compare changing only the regression weights "
    "of improvements (1 or 4) and regressions (skip, copy, attenuate by half, zero residual at weight 1 or 4). "
    "All other examples unaltered. Use i%5 != 0 only, 35 gains and 45 regressions. Use 75 and 100 percent "
    "of each projection, repeat full 215 controls and direct 176, all to online GRPO on column 623 only. "
    "Repeat above 48 with 95003 including reference. Stop at verified 50.")


def register():
    source=read(BANK/"registration.json")
    assert source["code"]==digest(HERE/"service_start_rescue49.py")
    assert source["driver"]==digest(HERE/"service_startdelta49.py")
    assert source["actor"]==digest(ACTOR/"weights.pt") and source["teacher"]==digest(TEACHER/"weights.pt")
    assert source["outcomes"]==digest(DATA/TAG/"result.json")
    assert read(BANK/"result.json")["registration"]==digest(BANK/"registration.json")
    register_design(OUT,Path(__file__),["service_startbasis49","service_start_rescue49"],DESCRIPTION,
        dict(arms=ARMS,ridge=RIDGE,strengths=STRENGTHS,profile=digest(BANK/"result.json")))


def split(z):
    keep=z["fit"]
    y=z["desired"][keep]
    b=z["base"][keep]>0
    a=z["r"][keep].gather(1,y.argmax(1)[:,None]).flatten()>0
    gain=a & ~b
    loss=b & ~a
    j=read(BANK/"result.json")["profiles"]["fit"]
    assert int(gain.sum())==j["gained"]==35 and int(loss.sum())==j["loss"]==45
    assert len(y)==768 and int(b.sum())==313
    return gain,loss


def weighted(x,y,gain,loss,params):
    up,down,scale=params
    w=x.new_ones(len(x))
    w[gain]=up
    w[loss]=down
    v=y.clone()
    v[loss]*=scale
    root=w.sqrt()[:,None]
    return ridge(x*root,v*root)


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    z=data("cpu")
    gain,loss=split(z)
    g=torch.Generator().manual_seed(SEED)
    x=torch.randn(768,71,generator=g)
    y=.05*torch.randn(768,8,generator=g)
    checks={}
    for name,p in ARMS.items():
        w=weighted(x,y,gain,loss,p)
        # Compare actual repeated observations to weighted normal equations.
        blocks=[~(gain|loss)]+[gain]*p[0]+[loss]*p[1]
        a=torch.cat([x[m]for m in blocks])
        b=torch.cat([y[m]*(p[2]if m is loss else 1.)for m in blocks])
        alt=ridge(a,b)
        assert torch.allclose(w,alt,atol=1.e-7,rtol=0.)
        _,m=prove(z,w,1.)
        assert m["later_diff"]==0
        checks[name]=dict(rows=len(a),later=m["later_diff"])
    register()
    preflight(z,OUT,checks)


@torch.inference_mode()
def nominate():
    z=data("cuda")
    gain,loss=split(z)
    x=z["x"][z["fit"]][:,COLUMNS]
    y=center(z["desired"][z["fit"]]-z["q"][z["fit"]])
    solutions={k:weighted(x,y,gain,loss,p)for k,p in ARMS.items()}
    old=x.new_tensor(read(PRIOR/"solution.json")["coefs"]["local"])
    assert torch.allclose(solutions["full"],old,atol=2.e-6,rtol=0.)
    controls={"full"+str(i):PRIOR/f"local{i}"/"0"for i in STRENGTHS}
    nominate_models(OUT,z,solutions,STRENGTHS,controls)


if __name__=="__main__":
    dispatch(OUT,PREVIOUS,register,nominate,check)
