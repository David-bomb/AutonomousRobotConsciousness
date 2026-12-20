"""Сравнить перенос обучения на дополнительных картах при равном числе изменений на train."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from service_radial47 import policy,ONLINE
import service_select48 as teacher
import service_reludose49 as base
from service_reludose49 import core,bank,UNITS,ACTOR,DATA,TAG,FOLDER

OUT=HERE/"selectdose49"
PREVIOUS="reludose49"
ROOT=HERE/"select48"
DONOR=ROOT/"extrasparseraise/1024"
SCALES=(.0625,.125,.25,.375,.5,.625,.75,.8125,.875,.9375)
ARMS=["direct","fold","full"]+[name+str(i)for i in range(len(SCALES))for name in ("scale","threshold")]


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post176.py","service_post49.py","service_post48.py",
            "service_linear48.py","service_reludose49.py","service_relu48.py","service_select48.py",
            "service_detour48.py","service_lesson48.py","service_head_training.py","service_window_training.py",
            "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(DATA/TAG/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        donor=digest(DONOR/"fit.json"),teacher=digest(DONOR/"weights.pt"),source=digest(ROOT/"complete.json"),
        comparison=digest(HERE/PREVIOUS/"registration.json"),arms=ARMS,units=UNITS,scales=SCALES,
        columns=core.ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="As in 208, on the same actor from 176. Use four out of eight spare units. Transfer the "
        "phase 186 extrasparseraise solution after 1024 CUDA updates on extra service maps. Match changes "
        "on 44680 training states by adjusting the common activation threshold vs output scale. "
        "Report actual differences. Compare both controls and full transfer. No supplementary fit. "
        "Continue GRPO on twenty service inputs. Repeat best vs direct if above 48. Verify at 50.")
    course.register(OUT/"registration.json",spec)


def build(device,x,first,mode,scale=1.,threshold=0.):
    net=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    if mode=="direct":return net
    spare=core.collapse(net,UNITS)
    assert len(spare)==8 and net.head[0](x)[:,list(UNITS[:8])].min()>0
    if mode=="fold":return net
    theta=x.new_tensor(read(DONOR/"fit.json")["coefficients"])
    active=spare[:4]
    teacher.write(net,teacher.channels(device),active,theta,1.)
    net.head[2].weight[:,active]*=scale
    net.head[0].bias[active]-=threshold
    return net


def paired():
    return patch.multiple(base,SCALES=SCALES,ARMS=ARMS,build=build,OUT=OUT)


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(ACTOR/"dev-native-cpu-replay.json")["weights"]==digest(ACTOR/"weights.pt")
    p=read(ROOT/"nominations.json")["nominees"]["select48-extrasparseraise-1024"]
    assert p["weights"]==digest(DONOR/"weights.pt")
    assert read(HERE/PREVIOUS/"check.json")["registration"]==digest(HERE/PREVIOUS/"registration.json")
    x,a,first,win=bank("cpu")
    full=build("cpu",x,first,"full")
    donor=policy(DONOR/"weights.pt","cpu")
    units=teacher.TAKE[8:]
    spare=list(UNITS[8:12])
    assert len(units)==len(spare)==4
    for i,j in zip(units,spare,strict=True):
        assert torch.equal(donor.head[0].weight[i],full.head[0].weight[j])
        assert torch.equal(donor.head[0].bias[i],full.head[0].bias[j])
        assert torch.equal(donor.head[2].weight[:,i],full.head[2].weight[:,j])
    with paired():
        checks={k:p for k,_,p in base.candidates("cpu",x,a,first,win)}
    assert list(checks)==ARMS and checks["fold"]["changed"]==0 and checks["full"]["changed"]>0
    gaps=[abs(v["target"]-v["changed_vs_fold"])for v in checks.values()if "target"in v]
    assert max(gaps)<=2
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,
        n=len(x),max_gap=max(gaps),equal_donor_units=4,matched=len(gaps)//2))
    print("full",checks["full"],"max_gap",max(gaps),"pairs",
          [(checks["scale"+str(i)]["changed"],checks["threshold"+str(i)]["changed"])for i in range(len(SCALES))])


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:
        with paired(),patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=base.nominate):
            core.main()
    else: raise SystemExit("Use --check or no arguments")
