"""Перенос поправки после обучения на примерах столкновений при одинаковом выходном весе."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from service_radial47 import policy,ONLINE
import service_oneunit48 as donor
import service_reludose49 as base
from service_reludose49 import core,bank,ACTOR,DATA,TAG,FOLDER

OUT=HERE/"movedose49"
PREVIOUS="fixedwake49"
ROOT=HERE/"movement48"
SCALES=(.0125,.025,.05,.075,.1,.15,.2)
TYPES=("move","equal","all")
PICKS=read(ROOT/"screening.json")["picks"]
TEACHERS={key:PICKS["base"+key+"raise"]["unit"]for key in TYPES}


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post176.py","service_post49.py","service_post48.py",
            "service_reludose49.py","service_relu48.py","service_oneunit48.py","service_movement48.py",
            "service_head_training.py","service_window_training.py","service_lesson48.py","own_grpo_transfer.py",
            "night.py","objectives.py","pooled_groups.py")},
        baseline=digest(DATA/TAG/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        donor=digest(ROOT/"screening.json"),reference=digest(ROOT/"complete.json"),source=digest(ROOT/"check.json"),
        lessons=TYPES,unit=donor.UNIT,scales=SCALES,columns=core.ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,
        online_lr=.000025,epochs=2,
        design="Balance the three phase 192 local positive corrections on one phase 176 checkpoint. Same direction, "
        "input offset, ridge and output amplitude in each triple. Match 1459 movement substitutions to 1459 drawn "
        "from the same sites ignoring movement, plus 1996 total. The latter is a size and composition comparison. "
        "Seven output amplitudes, direct and disabled neuron controls. No action filter at any time. "
        "Apply unchanged pooled GRPO on twenty service inputs. Second seed above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def candidates(device,x,a,first,win):
    ref=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    disabled=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    donor.install(disabled,dict(kind="disabled"))
    assert torch.equal(ref.head(x).argmax(1),a)
    q=disabled.head(x)
    for k,net in (("direct",ref),("off",disabled)):
        different=net.head(x).argmax(1)!=a
        yield k,net,dict(changed=int(different.sum()),on_wins=int((win&different).sum()))
    for i,amp in enumerate(SCALES):
        for k,unit in TEACHERS.items():
            net=policy(ACTOR/"weights.pt",device).requires_grad_(False)
            donor.install(net,dict(unit,amplitude=amp))
            h=net.head[0](x)[:,donor.UNIT].relu()
            predicted=q.clone()
            predicted[:,unit["direction"]]+=amp*h
            out=net.head(x)
            assert not h[first].any() and torch.allclose(predicted,out,atol=2.e-5,rtol=0.)
            mask=out.argmax(1)!=a
            yield k+str(i),net,dict(lesson=k,amplitude=amp,changed=int(mask.sum()),
                on_wins=int((win&mask).sum()),first=int((first&mask).sum()))


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(ROOT/"screening.json")["registration"]==read(ROOT/"check.json")["registration"]==digest(ROOT/"registration.json")
    assert read(ACTOR/"dev-native-cpu-replay.json")["weights"]==digest(ACTOR/"weights.pt")
    assert {(v["direction"],v["ridge"],v["offset"],v["sign"])for v in TEACHERS.values()}=={(3,.01,.5,1)}
    audit=read(ROOT/"check.json")["audit"]
    assert [(audit[k]["positive_fit"],audit[k]["collisions_fit"],audit[k]["sites_fit"])for k in TYPES]==[
        (1459,0,1049),(1459,170,1049),(1996,537,1049)]
    assert PICKS["basemovelower"]["unit"]==PICKS["baseequallower"]["unit"]
    x,a,first,win=bank("cpu")
    infos={}
    for arm,net,rec in candidates("cpu",x,a,first,win):
        infos[arm]=rec
        if arm in ("direct","off"):continue
        origin=policy(ROOT/("base"+rec["lesson"]+"raise")/"0/weights.pt","cpu")
        assert torch.equal(net.head[0].weight[donor.UNIT],origin.head[0].weight[donor.UNIT])
        assert torch.equal(net.head[0].bias[donor.UNIT],origin.head[0].bias[donor.UNIT])
    assert len(infos)==2+len(TYPES)*len(SCALES)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),
        changed=infos,audit=audit,equal_incoming_weights=True,identical_lower=True))
    print("arms",len(infos),"changed example",infos["move4"],infos["equal4"],infos["all4"])


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:
        with patch.multiple(base,candidates=candidates,OUT=OUT),patch.multiple(
                core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=base.nominate):
            core.main()
    else: raise SystemExit("Use --check or no arguments")
