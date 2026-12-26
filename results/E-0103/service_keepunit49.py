"""Сохранение действий на успешных маршрутах при переносе одного нейрона."""
from pathlib import Path
import sys
from unittest.mock import patch
import torch

from protocol import HERE, course, digest, read, SEED
from frontier_data import FOLDER
from service_radial47 import policy, state, ONLINE
import service_guard49 as guard
import service_skillshift48 as core
import service_oneunit48 as donor
from service_skills46_training import service
import service_head_training as head

OUT = HERE/"keepunit49"
PREVIOUS = "recall176"
ACTOR = guard.ACTOR
UNIT = donor.UNIT
TEACHERS = ("localraise","locallower","bothlower")
CHOICES = read(donor.OUT/"screening.json")["picks"]
CAP = 384


def register():
    spec = dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        source=digest(donor.OUT/"screening.json"),raw=digest(HERE/"strength48/nominations.json"),
        observations=guard.manifest(),reference=digest(guard.OUT/"registration.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),skills_val=digest(core.SKILLS/"validation.json"),
        teachers=TEACHERS,unit=UNIT,limit=CAP,settings=["raw","bias","input20","input80","output"],
        columns=core.ONLINE_COLS,online=ONLINE,online_lr=.000025,T=.25,G=4,starts=16,epochs=2,
        code={f:digest(HERE/f) for f in ("service_guard49.py","service_oneunit48.py","service_skillshift48.py",
            "service_skills46_training.py","service_head_training.py","service_window_training.py","service_post176.py",
            "service_post49.py","service_post48.py","service_radial47.py","service_lesson48.py",
            "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        design="Frozen phase 176 eachnativefull and unit 30 disabled controls. Compare three trained unit replacements "
        "from 166, as in 178, raw versus bias-only, projection of that unit's inputs preserving 20 or 80 percent "
        "of previous winning action gaps, and output weight projection as in 199. All constraints apply solely "
        "to successful native training states. On CUDA project the incoming weights onto the most violated half-space "
        "with final common bias reduction if still necessary. No inference-time changes. All 17 branches continue "
        "GRPO on service columns. Second seed above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def base(x,a):
    net = policy(ACTOR/"weights.pt",x.device).requires_grad_(False)
    donor.install(net,CHOICES["disabled"])
    q = net.head(x)
    assert torch.equal(q.argmax(1),a)
    return net,q


def bounds(q,a,d,amp,fraction):
    assert amp!=0 and 0<fraction<1
    if amp>0:
        active = a!=d
        gap = q.gather(1,a[:,None]).squeeze(1)-q[:,d]
    else:
        active = a==d
        other = q.clone()
        other[:,d] = -torch.inf
        gap = q[:,d]-other.max(1).values
    assert (gap[active]>=0).all()
    return active,gap[active].double()*(1-fraction)/abs(amp)


def project_input(x,w,b,ceiling,cap):
    # Last feature is one. Projection therefore also accounts for the neuron's bias.
    a = torch.cat((x.double(),torch.ones_like(x[:,:1],dtype=torch.float64)),dim=1)
    theta = torch.cat((w.double(),b.double().reshape(1))).clone()
    bound = ceiling.double()-2.e-5
    iterations = 0
    while True:
        excess,k = (a@theta-bound).max(0)
        if excess <= 1.e-9 or iterations>=cap:
            break
        normal = a[k]
        theta.sub_(normal * (excess/normal.square().sum()))
        iterations += 1
    fallback = float(excess.clamp(min=0))
    theta[-1] -= fallback
    assert (a@theta-bound).max()<1.e-8
    return theta[:-1].to(w.dtype),theta[-1].to(b.dtype),iterations,fallback


def build(x,a,q,p,setting):
    net = policy(ACTOR/"weights.pt",x.device).requires_grad_(False)
    if p is None:
        return net,{}
    donor.install(net,p)
    if setting in ("raw","disabled"):
        return net,{}
    assert x.is_cuda
    if setting=="output":
        h = net.head[:2](x)
        w = net.head[2].weight
        delta = torch.zeros_like(w)
        delta[:,UNIT] = w[:,UNIT]
        w[:,UNIT] = 0.
        assert torch.allclose(net.head(x),q,atol=2.e-5)
        step,rank,scale = guard.project(h,q,a,delta,guard.LIMIT)
        baseline = w.clone()
        for j in range(30):
            w.copy_(baseline+step)
            if torch.equal(net.head(x).argmax(1),a):
                return net,dict(rank=rank,scale=scale,halvings=j)
            step.mul_(.5)
        raise AssertionError("output rounding")
    fraction = .8 if setting=="input80" else .2
    active,limit = bounds(q,a,p["direction"],p["amplitude"],fraction)
    layer = net.head[0]
    cols = donor.INPUTS["both" if p["kind"].startswith("both") else "local"]
    assert torch.equal(layer.weight[UNIT,:cols[0]],torch.zeros_like(layer.weight[UNIT,:cols[0]]))
    use = active & (x[:,623]==0.)
    limit = limit[x[active,623]==0.]
    w,b,it,shift = project_input(x[use][:,cols],layer.weight[UNIT,cols],layer.bias[UNIT],limit,
                                  0 if setting=="bias" else CAP)
    layer.weight[UNIT,cols] = w
    layer.bias[UNIT] = b
    layer.weight[UNIT,623] = -(w.abs().sum()+b.abs()+10.).clamp(min=50.)
    assert (layer(x[x[:,623]>0])[:,UNIT] < 0).all()
    # Float32 rounding must not introduce a newly selected action.
    for j in range(12):
        if torch.equal(net.head(x).argmax(1),a):
            return net,dict(fraction=fraction,iterations=it,bias_reduction=shift,rounding_steps=j)
        layer.bias[UNIT] -= .0001*(2**j)
    raise AssertionError("input rounding")


def smoke():
    x = torch.tensor([[2.,-1.],[.5,.1],[.5,2.],[1.,1.]],dtype=torch.float64)
    q = torch.tensor([[1.,0.],[1.,2.],[.1,0.],[0.,3.]],dtype=torch.float64)
    a = q.argmax(1)
    for d in (0,1):
        for amp in (.4,-.2):
            for frac in (.2,.8):
                pick,limit = bounds(q,a,d,amp,frac)
                assert pick.sum()==2
                for cap in (0,64):
                    w,b,n,s = project_input(x[pick],x.new_tensor([3.,1.]),x.new_tensor(1.),limit,cap)
                    new = q.clone()
                    new[:,d] += amp*(x@w+b).relu()
                    assert torch.equal(new.argmax(1),a)
                    assert ((new[:,0]-new[:,1]).abs()>=frac*(q[:,0]-q[:,1]).abs()).all()
                    assert n<=cap and s>=0


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    smoke()
    x,h,ref,a = guard.train_set("cpu")
    _,q = base(x,a)
    reports = {}
    for key in TEACHERS:
        p = CHOICES[key]
        net,_ = build(x,a,q,p,"raw")
        cols = donor.INPUTS["both" if key.startswith("both") else "local"]
        assert p["kind"].startswith(key[:3])
        vec = net.head[0].weight[UNIT]
        assert all(i in cols+[623] for i in torch.nonzero(vec).flatten().tolist())
        h = net.head[:2](x)
        z = q.clone()
        z[:,p["direction"]] += p["amplitude"]*h[:,UNIT]
        actual = net.head(x)
        assert torch.allclose(z,actual,atol=2.e-5)
        for frac in (.2,.8):
            use,ceiling = bounds(q,a,p["direction"],p["amplitude"],frac)
            assert len(ceiling)>0 and (ceiling>=0).all()
        reports[key] = dict(changed=int((actual.argmax(1)!=a).sum()),active=int((h[:,UNIT]>0).sum()))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),synthetic=16,
        guarded=len(a),disabled_changes=int((q.argmax(1)!=a).sum()),teachers=reports))
    print(read(OUT/"check.json"))


@torch.inference_mode()
def nominate():
    x,_,_,a = guard.train_set("cuda")
    _,q = base(x,a)
    candidates = [("direct",None,"direct"),("disabled",CHOICES["disabled"],"disabled")]
    candidates.extend((k+setting,CHOICES[k],setting) for k in TEACHERS
                      for setting in ("raw","bias","input20","input80","output"))
    results = []
    for arm,p,setting in candidates:
        folder = OUT/arm/"0"
        net,details = build(x,a,q,p,setting)
        changes = int((net.head(x).argmax(1)!=a).sum())
        if setting!="raw":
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
