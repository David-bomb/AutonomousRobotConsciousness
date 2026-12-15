"""Проверка направления нейрона 71 по фактическим продолжениям первых восьми команд."""
from pathlib import Path
import torch

from service_start49_training import load,source,ROOT
from service_radial47 import policy
from service_linear48 import collapse
from service_reludose49 import UNITS
from service_firstgreedy48 import stats
from service_postcredit48_v2 import data_of,BANK
from frontier_data import FOLDER
from protocol import HERE,digest,read,course

OUT=HERE/"unit71-first-v2"
TAG="minus100"
ACTOR=source(TAG)
UNIT=71


def data(device):
    g=load(TAG)
    x=g["head"].to(device)
    q=g["q"].to(device)
    a=g["action"].to(device)
    r=g["rewards"].to(device)
    original=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    assert torch.equal(original.head(x).argmax(1),a)
    idx=torch.arange(len(x),device=device)
    fit=(idx//4)%5!=0
    assert len(x)==3840 and int(fit.sum())==3072 and UNIT not in UNITS
    assert (x[:,623]==1).all()
    scores=original.head(x)
    w=original.head[2].weight[:,UNIT].clone()
    h=original.head[0](x)[:,UNIT]
    assert torch.equal(scores.argmax(1),a) and torch.allclose(q,scores,atol=2.e-5,rtol=0.)
    return dict(x=x,q=scores,a=a,r=r,base=r[idx,a],fit=fit,idx=idx,native=idx%4==0,h=h,w=w)


def report(z,q,keep):
    idx,z0=z["idx"],z["base"]
    yes=z["r"][idx,q.argmax(1)]>0
    gains=keep&yes&(z0==0)
    loss=keep&(~yes)&(z0>0)
    changed=keep&(q.argmax(1)!=z["a"])
    return dict(n=int(keep.sum()),original=int(((z0>0)&keep).sum()),won=int((yes&keep).sum()),
        different=int(changed.sum()),gained=int(gains.sum()),lost=int(loss.sum()),
        activated=int((changed&(z["h"]>=0)).sum()))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    reg=dict(actor=digest(ACTOR/"weights.pt"),code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),
        bank=digest(ROOT/TAG/"result.json"),first=digest(HERE/"service_start49_training.py"),
        source=digest(HERE/"firstmargin49/complete.json"),same=digest(HERE/"initial-consistency/212/online.json"),
        probe=digest(BANK/"0/result.json"),unit=UNIT,units=UNITS,
        previous=digest(HERE/"unit71-first/registration.json"),rejected=digest(HERE/"service_context71.py"),
        design="No compression in this version. Record mismatch counts from both rejected controls. From the frozen phase 170 minus100 actor. Compare unit 71 bias +1 on first step, forcing "
        "the full positive contribution or its exact opposite, with all other actions computed by the original "
        "network in the measured native or rotated orientation. No training. Parent index % 5 == 0 diagnostic only.")
    course.register(OUT/"registration.json",reg)
    z=data("cpu")
    q=z["q"]
    w=z["w"]
    activated=(z["h"]+1).relu()-z["h"].relu()
    cases={"direct":q,"bias":q+activated[:,None]*w,"positive":q+w,"negative":q-w}
    unchanged,_,_=data_of(0)
    x=unchanged["head"][unchanged["step"]>0]
    net=policy(ACTOR/"weights.pt","cpu").requires_grad_(False)
    before=net.head(x)
    h=net.head[0](x)[:,UNIT]
    assert (x[:,623]==0).all() and float(h.max())<-10.
    probes={}
    samples=torch.cat((z["x"],x))
    expected=net.head(samples)
    for size in (12,16):
        model=policy(ACTOR/"weights.pt","cpu").requires_grad_(False)
        collapse(model,UNITS[:size])
        out=model.head(samples)
        wrong=out.argmax(1)!=expected.argmax(1)
        probes[str(size)]=dict(first=int(wrong[:len(z["x"])].sum()),later=int(wrong[len(z["x"]):].sum()),maximum=float((out-expected).abs().max()))
    assert probes["16"]["first"]==3 and probes["16"]["later"]==4 and probes["12"]["later"]==3
    assert torch.equal(net.head(x),before)
    profiles={case:{key:report(z,scores,keep) for key,keep in (("fit",z["fit"]),("unused",~z["fit"]),
        ("native",z["fit"]&z["native"]),("other",~z["fit"]&z["native"]))}for case,scores in cases.items()}
    for key,v in profiles.items():print(key,v["fit"],v["unused"])
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),
        profiles=profiles,checked_later=len(x),negative_max=float(h.max()),rejected=probes,direction=z["w"].tolist()))


if __name__=="__main__":
    main()
