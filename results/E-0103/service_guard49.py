"""Перенос поправки выходного слоя с ограничением изменений на успешных маршрутах train."""
from pathlib import Path
import sys
from unittest.mock import patch
import torch

from protocol import HERE, course, digest, read, SEED
from frontier_data import FOLDER
from service_radial47 import policy, state, ONLINE
from service_post48 import merged
from service_post176 import OUT as BANK, PARENTS, source, TRIAL
from service_skills46_training import service
import service_head_training as head
import service_skillshift48 as core

OUT = HERE / "guard49"
PREVIOUS = "credit50post"
TAG = "eachnativefull"
ACTOR = PARENTS[TAG]
SUPPLY = core.OUT
TEACHERS = {k:SUPPLY/("out"+k)/"256" for k in ("before","visible","both","all")}
KEY = "head.2.weight"
FRAC = .20
LIMIT = 384


def manifest():
    return {f"{i:04d}.npz":digest(BANK/TAG/f"{i:04d}.npz") for i in range(0,960,20)}


def register():
    spec = dict(driver=digest(Path(__file__)), device="cuda", seed=SEED, actor=digest(ACTOR/"weights.pt"),
        source=digest(core.SOURCE/"weights.pt"), teacher={k:digest(f/"weights.pt") for k,f in TEACHERS.items()},
        selection=digest(SUPPLY/"nominations.json"), outputs=KEY, train=digest(FOLDER/"train.json"),
        observations=manifest(), trajectories=digest(TRIAL/TAG/"result.json"), capture=digest(BANK/TAG/"registration.json"),
        skills_val=digest(core.SKILLS/"validation.json"), held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_skillshift48.py","service_skills46_training.py","service_head_training.py",
            "service_window_training.py","service_post176.py","service_post49.py","service_post48.py","service_radial47.py",
            "service_lesson48.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        variants=["raw","norm","half","keep"], cap=LIMIT, fraction=FRAC, columns=core.ONLINE_COLS,
        online=ONLINE, online_lr=.000025, T=.25, G=4, starts=16, epochs=2,
        design="Frozen 176 network. Transfer each of four final weight deltas relative to 144 from 177. "
        "Remove the component along the most violated successful train action gap until all retain 20 percent of their "
        "original gap or reach the rank cap. Scale remaining update if needed. Compare full and half of this correction "
        "with the original and a norm-matched unprojected delta. No constraints on actions during evaluation. "
        "All branches continue service-column GRPO. Second seed above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def train_set(device):
    info = read(BANK/TAG/"registration.json")
    assert info["actor"] == digest(ACTOR/"weights.pt") and info["train"] == digest(FOLDER/"train.json")
    assert info["code"] == digest(HERE/"service_post49.py") and info["wrapper"] == digest(HERE/"service_post176.py")
    assert info["cache"] == digest(HERE/"service_post48.py") and info["baseline"] == digest(TRIAL/TAG/"result.json")
    rows,rides = source(TAG)
    cache = merged(BANK/TAG,manifest())
    idx = torch.from_numpy(cache["index"])
    step = torch.from_numpy(cache["step"])
    choice = torch.from_numpy(cache["action"])
    won = torch.from_numpy(cache["won"]) > 0
    assert len(rows) == 960 and sum(t["success"] for t in rides) == 389
    assert len(choice[won]) == sum(t["steps"] for t in rides if t["success"])
    start = torch.where(step == 0)[0]
    assert torch.equal(step,torch.arange(len(step))-start[idx])
    assert all(int((idx[won]==i).sum()) == t["steps"] for i,t in enumerate(rides) if t["success"])
    assert torch.equal(torch.tensor([t["success"] for t in rides]).bool()[idx],won)
    sequences = [t["commands"] for t in rides]
    assert all(int(sequences[i][j])==a for i,j,a in zip(idx.tolist(),step.tolist(),choice.tolist(),strict=True))
    x = torch.from_numpy(cache["head"])[won].to(device)
    a = choice[won].to(device)
    net = policy(ACTOR/"weights.pt",device).requires_grad_(False)
    h = net.head[:2](x)
    q = net.head[2](h)
    assert torch.equal(q.argmax(1),a)
    assert torch.allclose(q,torch.from_numpy(cache["q"])[won].to(device),atol=2.e-5)
    return x,h,q,a


def deltas(device):
    base = state(core.SOURCE)
    selected = read(SUPPLY/"nominations.json")["points"]
    assert torch.equal(state(ACTOR)[KEY],base[KEY])
    for name,p in TEACHERS.items():
        state_dict = state(p)
        item, = (z for z in selected if z["arm"] == "out"+name and z["step"] == 256)
        assert item["weights"] == digest(p/"weights.pt")
        assert all(torch.equal(state_dict[k],base[k]) for k in base if k!=KEY)
        delta = state_dict[KEY]-base[KEY]
        assert torch.isfinite(delta).all() and delta.norm()>0
        yield name,delta.to(device)


def relative(q,a):
    return q-q.gather(1,a[:,None])


def project(h,q,a,delta,limit):
    """Orthogonal projection onto the intersection of selected equalities in weight space."""
    h = h.double()
    gap = -relative(q.double(),a)
    assert gap.min()>=0 and 0<FRAC<1
    d = delta.double().clone()
    basis = d.new_empty((limit,d.numel()))
    rank = 0
    while True:
        harm = relative(h@d.T,a)
        excess = harm-(1-FRAC)*gap
        value,pos = excess.flatten().max(0)
        if value <= 1.e-12 or rank >= limit:
            break
        i,j = divmod(int(pos),q.shape[1])
        vec = torch.zeros_like(d)
        vec[j] = h[i]
        vec[a[i]] = -h[i]
        v = vec.flatten()
        if rank:
            u = basis[:rank]
            for _ in range(2):
                v.sub_((u@v)@u)
        length = v.norm()
        if length < 1.e-10:
            break
        v.div_(length)
        basis[rank] = v
        rank += 1
        d.sub_(v.view_as(d) * torch.dot(v,d.flatten()))
    scale = 1.
    if value > 1.e-12:
        pos = harm > 1.e-12
        scale = min(1.,float(((1-FRAC)*gap[pos]/harm[pos]).min()))
        d.mul_(scale)
    assert (relative(h@d.T,a)-(1-FRAC)*gap).max() < 1.e-9
    assert d.norm() <= delta.double().norm()+1.e-10
    return d.to(delta.dtype), rank, scale


def options(x,h,q,a,update):
    assert x.is_cuda
    guarded, rank, factor = project(h,q,a,update,LIMIT)
    net = policy(ACTOR/"weights.pt",x.device).requires_grad_(False)
    w = net.head[2].weight
    base = w.clone()
    # Check the final stored float32 layer, including rounding at the decision boundary.
    for i in range(30):
        w.copy_(base+guarded)
        good = torch.equal(net.head(x).argmax(1),a)
        w.copy_(base+.5*guarded)
        if good and torch.equal(net.head(x).argmax(1),a):
            break
        guarded.mul_(.5)
    else:
        raise AssertionError("rounding")
    ratio = guarded.double().norm()/update.double().norm()
    assert 0<ratio<=1.00001
    changes = {"raw":update, "norm":update*float(ratio), "half":.5*guarded, "keep":guarded}
    assert abs(float(changes["norm"].norm()-guarded.norm())) < 1.e-6
    return changes, dict(rank=rank, scale=factor, halvings=i, relative_norm=float(ratio))


def smoke():
    # A two-state example. The harmful coordinate is removed, an unrelated coordinate remains.
    h = torch.eye(2)
    a = torch.tensor([0,1])
    q = torch.tensor([[2.,1.],[0.,3.]])
    d = torch.tensor([[0.,0.],[2.,1.]])
    value,k,s = project(h,q,a,d,2)
    assert k==1 and s==1. and torch.allclose(value,torch.tensor([[1.,0.],[1.,1.]]))
    assert torch.equal((q+h@value.T).argmax(1),a)
    partial,k,s = project(h,q,a,d,0)
    assert k==0 and abs(s-.4)<1.e-8 and torch.equal((q+h@partial.T).argmax(1),a)
    old,k,s = project(h,q,a,-d,2)
    assert k==0 and s==1 and torch.equal(old,-d)


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    smoke()
    replay = read(ACTOR/"dev-native-cpu-replay.json")
    assert replay["weights"]==digest(ACTOR/"weights.pt") and replay["all_records_equal"] and replay["dev"]==49
    x,h,q,a = train_set("cpu")
    reports = {}
    for name,update in deltas("cpu"):
        net = policy(ACTOR/"weights.pt","cpu")
        net.head[2].weight.add_(update)
        actual = net.head(x)
        err = float((q+h@update.T-actual).abs().max())
        assert err<2.e-5
        reports[name] = dict(error=err, changes=int((actual.argmax(1)!=a).sum()))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"), smoke=True,
        observations=len(a), train_wins=389, raw=reports))
    print(read(OUT/"check.json"))


@torch.inference_mode()
def nominate():
    x,h,q,a = train_set("cuda")
    candidates = {"direct":(torch.zeros_like(state(ACTOR)[KEY],device="cuda"),{})}
    for teacher,delta in deltas("cuda"):
        variants,receipt = options(x,h,q,a,delta)
        for setting,w in variants.items():
            candidates[teacher+setting] = (w,receipt)
    results = []
    for arm,(delta,details) in candidates.items():
        folder = OUT/arm/"0"
        net = policy(ACTOR/"weights.pt","cuda").requires_grad_(False)
        net.head[2].weight.add_(delta)
        changes = int((net.head(x).argmax(1)!=a).sum())
        if arm.endswith(("keep","half")) or arm=="direct":
            assert changes==0
        cfg = dict(arm=arm,budget=0,synthesis=details,protected_changes=changes,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        s = head.evaluate(net,folder,cfg)
        if arm=="direct":
            assert read(folder/"dev/rides.json")==read(ACTOR/"dev/rides.json")
        results.append(dict(arm=arm,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=details,
            protected_changes=changes,**service(folder),**{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    nominees = {f'{OUT.name}-{p["arm"]}-0':p for p in results}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        check()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate):
            core.main()
    else:
        raise SystemExit("Use --check or no arguments")
