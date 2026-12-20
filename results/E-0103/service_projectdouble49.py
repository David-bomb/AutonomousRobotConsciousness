"""Перенос поправки входного слоя при ограниченном числе изменений на train."""
from pathlib import Path
import sys
from unittest.mock import patch
import torch
from torch.nn.functional import linear

from protocol import HERE, course, digest, read, SEED
from frontier_data import FOLDER
from service_radial47 import policy, state, ONLINE
import service_guard49 as guard
import service_doublegain49 as transfer
import service_skillshift48 as core
from service_skills46_training import service
import service_head_training as head

OUT = HERE/"projectdouble49"
PREVIOUS = "credit176"
ACTOR = transfer.ACTOR
COLUMNS = transfer.COLUMNS
CAP = 1536
LIMITS = (64,16,0)
FRACTION = .20


def register():
    spec = dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        source=digest(core.SOURCE/"weights.pt"),teacher=digest(transfer.DONOR/"weights.pt"),
        comparison=digest(transfer.OUT/"registration.json"),observations=guard.manifest(),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        skills_val=digest(core.SKILLS/"validation.json"),cap=CAP,limits=LIMITS,margin_fraction=FRACTION,part=COLUMNS,
        columns=core.ONLINE_COLS,online=ONLINE,online_lr=.000025,T=.25,G=4,starts=16,epochs=2,
        code={f:digest(HERE/f) for f in ("service_doublegain49.py","service_guard49.py","service_skillorder48.py",
            "service_skillshift48.py","service_skills46_training.py","service_head_training.py","service_window_training.py",
            "service_post176.py","service_post49.py","service_post48.py","service_radial47.py",
            "service_lesson48.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        design="Same weight delta and column subsets as in 205. Starting at the full delta, project it onto the tangent "
        "half-space for the worst action-gap violation on prior successful training states at each iteration. "
        "Record first points with at most 64/16/0 changed choices. Cap the Frobenius norm by the original norm. "
        "If a tighter limit is not reached, shrink by 5 percent per step and finally return to the unchanged weights. "
        "Compare to scalar multiplication of the raw delta to the same norm. Report projection iterations separately "
        "from GRPO updates. Every accepted network runs without constraints. All branches continue GRPO G4. "
        "Second seed above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def proposals(net,x,a,raw,cols,limits,cap):
    # For q_bad - q_old the derivative is the outer product of the active output contrast and x[cols].
    first,last = net.head[0],net.head[2]
    base = first.weight
    q0 = net.head(x)
    assert torch.equal(q0.argmax(1),a)
    gap = q0.gather(1,a[:,None])-q0
    delta = raw.clone()
    norm = raw.norm()
    assert norm>0
    recorded = {}
    projections = shrinks = stalls = 0
    while True:
        w = base.clone()
        w[:,cols] += delta
        hidden = linear(x,w,first.bias)
        q = last(hidden.relu())
        assert torch.isfinite(q).all()
        changed = int((q.argmax(1)!=a).sum())
        for bound in limits:
            if changed<=bound and bound not in recorded:
                current = delta.clone()
                scale = float(current.double().norm()/raw.double().norm())
                assert 0<=scale<=1.00001
                stats = dict(limit=bound,changed=changed,steps=projections,shrinks=shrinks,scale=scale)
                recorded[bound] = (current,stats)
        if len(recorded)==len(limits):
            return recorded
        error = q-q.gather(1,a[:,None])+FRACTION*gap
        error.scatter_(1,a[:,None],-torch.inf)
        value,pos = error.flatten().max(0)
        i,j = divmod(int(pos),q.shape[1])
        vec = (last.weight[j]-last.weight[a[i]])*(hidden[i]>0)
        normal = vec[:,None]*x[i,cols][None]
        length = normal.square().sum()
        if projections<cap and length>1.e-14 and value>=0 and stalls<3:
            delta.sub_(normal*((value+2.e-5)/length))
            delta.mul_((norm/delta.norm().clamp(min=1.e-12)).clamp(max=1.))
            projections+=1
        else:
            stalls+=1
            if shrinks<180:
                delta.mul_(.95)
            else:
                delta.zero_()
            shrinks+=1
            assert shrinks<=181


def apply_delta(net,cols,d):
    net.head[0].weight[:,cols]+=d


def smoke():
    # Finite differences on a generic ReLU head. No parameters of the navigator are updated.
    torch.manual_seed(7207)
    model = torch.nn.Module()
    model.head = torch.nn.Sequential(torch.nn.Linear(8,12),torch.nn.ReLU(),torch.nn.Linear(12,4)).double()
    x = torch.randn(72,8,dtype=torch.float64)
    cols = [0,1,6]
    q = model.head(x)
    a = q.argmax(1)
    orig = model.head[0].weight
    b = model.head[0].bias
    last = model.head[2]
    raw = torch.randn(12,len(cols),dtype=torch.float64)
    i = 3
    j = int((a[i]+1)%4)
    h = model.head[0](x)
    gradient = ((last.weight[j]-last.weight[a[i]])*(h[i]>0))[:,None]*x[i,cols][None]
    def scalar(eps):
        w = orig.clone()
        w[:,cols]+=eps*raw
        y = last(linear(x,w,b).relu())
        return y[i,j]-y[i,a[i]]
    diff = abs(float((gradient*raw).sum()-(scalar(1.e-7)-scalar(-1.e-7))/2.e-7))
    assert diff<1.e-7
    test = []
    for cap in (0,128):
        items = proposals(model,x,a,raw,cols,(9,3,0),cap)
        for limit,(d,meta) in items.items():
            w = orig.clone()
            w[:,cols]+=d
            y = last(linear(x,w,b).relu())
            assert int((y.argmax(1)!=a).sum())==meta["changed"]<=limit
            assert abs(float(d.norm()-(raw*meta["scale"]).norm()))<1.e-9
            assert meta["steps"]<=cap
            test.append(meta)
    assert test[-1]["steps"]>0
    return diff,test


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    diff,tests = smoke()
    x,_,_,a = guard.train_set("cpu")
    d = transfer.delta("cpu")
    check = read(transfer.OUT/"check.json")
    assert check["registration"]==digest(transfer.OUT/"registration.json")
    for key,cols in COLUMNS.items():
        net=policy(ACTOR/"weights.pt","cpu")
        apply_delta(net,cols,d[:,cols])
        actual=int((net.head(x).argmax(1)!=a).sum())
        assert actual==check["checks"][key]["raw_changes"]
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),guarded=len(a),
        variants=1+2*len(COLUMNS)*len(LIMITS),derivative_error=diff,synthetic=tests,verified_raw=True))
    print("error",diff,"cases",len(tests),"steps",tests[-1]["steps"],"training observations",len(a))


@torch.inference_mode()
def nominate():
    x,_,q,a = guard.train_set("cuda")
    d = transfer.delta("cuda")
    initial = policy(ACTOR/"weights.pt","cuda").requires_grad_(False)
    candidates = [("direct",[],None,{})]
    for key,cols in COLUMNS.items():
        jump = d[:,cols]
        variants = proposals(initial,x,a,jump,cols,LIMITS,CAP)
        for limit,(step,info) in variants.items():
            simple = jump*info["scale"]
            assert abs(float(step.norm()-simple.norm()))<1.e-5
            for name,change in (("fix",step),("norm",simple)):
                candidates.append((key+name+str(limit),cols,change,dict(info,mode=name,columns=key)))
    results = []
    for arm,cols,delta,info in candidates:
        folder = OUT/arm/"0"
        net = policy(ACTOR/"weights.pt","cuda").requires_grad_(False)
        if delta is not None:
            apply_delta(net,cols,delta)
        out = net.head(x)
        changes = int((out.argmax(1)!=a).sum())
        if info.get("mode")=="fix":
            assert changes==info["changed"]<=info["limit"]
        cfg = dict(arm=arm,budget=0,synthesis=info,changed_actions=changes,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        s = head.evaluate(net,folder,cfg)
        if arm=="direct":
            assert torch.equal(q,out) and read(folder/"dev/rides.json")==read(ACTOR/"dev/rides.json")
        results.append(dict(arm=arm,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=info,
            changed_actions=changes,**service(folder),**{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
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
