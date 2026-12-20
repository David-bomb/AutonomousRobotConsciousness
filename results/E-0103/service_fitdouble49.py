"""Перенос поправки фазы 181 с коэффициентами, обученными на собственных продолжениях сети 176."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, course, digest, read, SEED
from frontier_data import FOLDER
from service_radial47 import policy, score, ONLINE
import service_post176 as fresh
import service_doublegain49 as transfer
import service_compact48 as compact
import service_skillshift48 as core
from service_skills46_training import service
import service_head_training as head

OUT = HERE/"fitdouble49"
PREVIOUS = "unitcap49"
TAG = "eachnativefull"
ACTOR = fresh.PARENTS[TAG]
BANK = fresh.OUT/TAG
LR = .03
T = .025
STEPS = (4,16,64)
# x, y, goal deltas, distances and availability, 7 tile symbols across the 3x3 window,
# previous direction, no previous direction, and previous move result.
KINDS = [0,0,1,1,2,3,2,3] + [4+j for _ in range(9) for j in range(7)] + [11]*8 + [12] + [13]*3
SHAPES = dict(one=(1,1),kind=(1,14),feature=(1,83),unit=(128,1),both=(128,14))
ARMS = {k+s:(k,i) for k in SHAPES for i,s in enumerate(("full","rescue"))}


def register():
    spec = dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        source=digest(core.SOURCE/"weights.pt"),teacher=digest(transfer.DONOR/"weights.pt"),
        comparison=digest(transfer.OUT/"registration.json"),bank=digest(BANK/"result.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),skills_val=digest(core.SKILLS/"validation.json"),
        kinds=KINDS,shapes=SHAPES,arms=ARMS,steps=STEPS,lr=LR,temperature_prepare=T,
        columns=core.ONLINE_COLS,online=ONLINE,online_lr=.000025,T=.25,G=4,starts=16,epochs=2,
        code={f:digest(HERE/f)for f in ("service_doublegain49.py","service_skillorder48.py","service_skillshift48.py",
            "service_skills46_training.py","service_head_training.py","service_window_training.py","service_post176.py",
            "service_post49.py","service_post48.py","service_radial47.py","service_lesson48.py","service_compact48.py",
            "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        design="Same localreverse transfer as 205. Learn signed tanh scales from zero, tied by input, unit or both. "
        "Only phase 176 measured first-change returns on native train, rescue or full. Never update teacher or CNN. "
        "Merge coefficients into the single ordinary 128x627 input matrix before any rides. GRPO on the 20 service "
        "columns for the direct control, every arm at 4 steps, best native/d32/d16/earlier per arm and every dev >=50. "
        "Repeat best and reference above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def data(device):
    assert ACTOR==transfer.ACTOR
    z,(a,b,r),rescue = fresh.verified(TAG)
    net = policy(ACTOR/"weights.pt",device).requires_grad_(False)
    x = z["head"].to(device)
    h = net.head[0](x)
    q = net.head[2](h.relu())
    assert len(x)==44680 and torch.equal(q.argmax(1),a.to(device))
    assert int(z["won"].sum())==20379 and int(z["won"][z["step"]==0].sum())==389
    assert torch.allclose(q,z["q"].to(device),atol=2.e-5)
    delta = transfer.delta(device)[:,544:]
    assert tuple(delta.shape)==(128,83) and len(KINDS)==83 and sorted(set(KINDS))==list(range(14))
    return dict(x=x,h=h,q=q,head=net.head[2],d=delta,a=a.to(device),b=b.to(device),
        won=(z["won"]>0).to(device),reward=(r.to(device),rescue.to(device)),k=torch.tensor(KINDS,device=device))


def update(z,u):
    scale = u.tanh()
    if scale.shape[1]==14:
        scale = scale[:,z["k"]]
    return z["d"]*scale


def predict(z,u):
    return z["head"]((z["h"] + z["x"][:,544:]@update(z,u).T).relu())


def loss(z,u,arm):
    return -score(predict(z,u),z["a"],z["b"],z["reward"][ARMS[arm][1]],temp=T)


@torch.no_grad()
def write(net,z,u):
    inp = net.head[0].weight
    before = inp.clone()
    inp[:,544:] += update(z,u)
    assert torch.equal(before[:,:544],inp[:,:544])
    actual = net.head(z["x"])
    err = float((actual-predict(z,u)).abs().max())
    assert err<2.e-5 and torch.isfinite(actual).all()
    diff = actual.argmax(1)!=z["a"]
    return dict(error=err,changed=int((inp!=before).sum()),changed_actions=int((diff&z["won"]).sum()),
                changed_failure_actions=int((diff&~z["won"]).sum()))


def check():
    torch.set_num_threads(1)
    z = data("cpu")
    check = {}
    # Gradients only, no fitting on CPU.
    for arm,(shape,i) in ARMS.items():
        u = torch.zeros(SHAPES[shape],requires_grad=True)
        objective = loss(z,u,arm)
        objective.backward()
        assert torch.equal(predict(z,u),z["q"])
        assert torch.isfinite(u.grad).all() and u.grad.norm()>0
        check[arm] = dict(before=-float(objective.detach()),norm=float(u.grad.norm()))
    probes = {}
    for shape,size in SHAPES.items():
        net = policy(ACTOR/"weights.pt","cpu")
        u = torch.linspace(-.4,.15,size[0]*size[1]).reshape(size)
        probes[shape] = write(net,z,u)
        assert probes[shape]["changed"]>0
        assert torch.allclose(update(z,torch.full(size,.3)),z["d"]*torch.tensor(.3).tanh())
    for name in ("full","rescue"):
        for shape in SHAPES:
            assert abs(check["one"+name]["before"]-check[shape+name]["before"])<1.e-6
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),probes=probes,checks=check,
        positions=len(z["a"]),protected=int(z["won"].sum()),trials=len(ARMS)*len(STEPS)))
    print("checked",len(check),"gradients",probes)


def point(z,arm,n):
    folder = OUT/arm/str(n)
    cfg = dict(arm=arm,budget=n,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return head.cached(folder,cfg)
    course.register(folder/"config.json",cfg)
    net = policy(ACTOR/"weights.pt","cuda").requires_grad_(False)
    if n:
        u = torch.zeros(SHAPES[ARMS[arm][0]],device="cuda")
        with patch.object(compact,"OUT",OUT):
            value = compact.fit(arm,folder,[u],lambda t:loss(z,t,arm),LR,n)
        changes = write(net,z,u.detach())
        course.register(folder/"fit.json",dict(loss=value,coefficients=u.detach().tanh().tolist(),**changes))
    s = head.evaluate(net,folder,cfg)
    if not n:
        assert read(folder/"dev/rides.json")==read(ACTOR/"dev/rides.json")
    return s


def nominate():
    z = data("cuda")
    results = []
    for arm,n in [("direct",0)]+[(tag,k) for k in STEPS for tag in ARMS]:
        s = point(z,arm,n)
        folder = OUT/arm/str(n)
        changed = read(folder/"fit.json")["changed_actions"] if n else 0
        results.append(dict(arm=arm,step=n,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed_actions=changed,
            **service(folder),**{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks = [p for p in results if p["dev"]>=50 or p["step"] in (0,STEPS[0])]
    for arm in ARMS:
        best = max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"]))
        if best not in picks:
            picks.append(best)
    nominees = {f'{OUT.name}-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        check()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate):
            core.main()
    else:
        raise SystemExit("Use --check or no arguments")
