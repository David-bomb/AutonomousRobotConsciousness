"""Перенос восьми нейронов с сопоставимым числом изменённых действий на train."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from service_radial47 import policy,ONLINE
import service_head_training as head
import service_relu48 as core
from service_post176 import verified,PARENTS,OUT as DATA
from frontier_data import FOLDER

OUT=HERE/"reludose49"
PREVIOUS="projectdouble49"
TAG="eachnativefull"
ACTOR=PARENTS[TAG]
MODE="pairsplus"
SCALES=(.0125,.025,.05,.075,.1,.15,.25,.5,.75)
UNITS=(59,123,69,72,50,120,106,46,89,97,16,57,121,19,15,44)
ARMS=["direct","fold","full"]+[name+str(i)for i in range(len(SCALES))for name in ("scale","threshold")]


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_post176.py","service_post49.py","service_post48.py",
            "service_linear48.py","service_compact48.py","service_relu48.py","service_lesson48.py",
            "service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py",
            "objectives.py","pooled_groups.py")},
        baseline=digest(DATA/TAG/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        donor=digest(core.receipt(MODE)),mode=MODE,comparison=digest(HERE/"relu48"/"complete.json"),
        arms=ARMS,units=UNITS,scales=SCALES,columns=core.ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,
        online_lr=.000025,epochs=2,
        design="Recompute the 16-unit fold of phase 184 on all 960 training parents of phase 176. "
        "Use eight released neurons for the earlier pairsplus weights, no inference-time modifiers. "
        "Compare scaling the eight outgoing columns to increasing their ReLU thresholds. For each fixed "
        "output scale, match the number of greedy changes over 44680 train observations relative to fold. "
        "Set the common threshold between adjacent breakpoints and report the realized difference. "
        "Include direct, fold without transfer and full transfer. No supplementary fit. "
        "Continue GRPO on twenty service inputs. Repeat best vs direct if above 48. Verify at 50.")
    course.register(OUT/"registration.json",spec)


def bank(device):
    z,(a,_,_),_=verified(TAG)
    x=z["head"].to(device)
    assert x.shape==(44680,627)
    first=(z["step"]==0).to(device)
    win=z["won"].bool().to(device)
    assert first.sum()==960 and win.sum()==20379 and torch.equal(x[:,623]==1,first)
    return x,a.to(device),first,win


def selection(net,x):
    h=net.head[0](x)
    w=net.head[2].weight.T
    q=net.head(x)
    a=q.argmax(1)
    count=(h>0).sum(0).tolist()
    order=sorted([u for u in range(len(count)) if count[u]>=.8*len(x) and u not in head.UNITS],
                 key=lambda u:(-count[u],u))
    take=[]
    for u in order:
        changed=q+h[:,u].clamp(max=0)[:,None]*w[None,u]
        if torch.equal(changed.argmax(1),a):
            take.append(u)
            q=changed
            if len(take)==16:break
    return tuple(take)


def cutoff(q,e,n):
    # Raising the shared threshold t adds relu(e_j - t) to action j.
    # An alternative j can overtake a only when e_j - gap_j exceeds both e_a and t.
    a=q.argmax(1,keepdim=True)
    margin=q.gather(1,a)-q
    opportunity=(e-margin).scatter(1,a,-torch.inf).max(1).values
    crossing=opportunity[opportunity>e.gather(1,a).flatten()].sort(descending=True).values
    assert len(crossing)>0
    if n==0:return float(crossing[0])+1.e-4
    if n>=len(crossing):return 0.
    return float((crossing[n-1]+crossing[n])/2)


def build(device,x,first,mode,scale=1.,threshold=0.):
    net=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    if mode=="direct":return net
    spare=core.collapse(net,UNITS)
    assert len(spare)==8 and net.head[0](x)[:,list(UNITS[:8])].min()>0
    if mode=="fold":return net
    core.transfer(net,spare,MODE,x[first])
    net.head[2].weight[:,spare]*=scale
    net.head[0].bias[spare]-=threshold
    return net


def candidates(device,x,a,first,win):
    ref=build(device,x,first,"direct")
    fold=build(device,x,first,"fold")
    full=build(device,x,first,"full")
    q0=ref.head(x)
    q=fold.head(x)
    e=full.head[0](x)[:,list(UNITS[8:])].relu()
    assert not e[first].any() and torch.equal(a,q0.argmax(1))
    assert torch.allclose(q+e,full.head(x),atol=2.e-5,rtol=0.)
    baseline=q.argmax(1)
    def count(logits):return int((logits.argmax(1)!=baseline).sum())
    for arm in ARMS:
        info=dict(scale=0.,threshold=0.)
        if arm in ("direct","fold","full"):
            net={"direct":ref,"fold":fold,"full":full}[arm]
            if arm=="full":info["scale"]=1.
        else:
            scale=SCALES[int(arm[-1])]
            target=count(q+scale*e)
            offset=cutoff(q,e,target) if arm.startswith("threshold") else 0.
            coeff=1. if arm.startswith("threshold") else scale
            info=dict(scale=coeff,threshold=offset,target=target)
            net=build(device,x,first,arm,coeff,offset)
        out=net.head(x)
        if arm!="direct":
            expected=q+info["scale"]*(e-info["threshold"]).relu()
            assert torch.allclose(out,expected,rtol=0.,atol=2.e-5)
            assert torch.equal(out[first].argmax(1),baseline[first])
        mask=out.argmax(1)!=a
        info.update(changed_vs_fold=count(out),changed=int(mask.sum()),on_wins=int((win&mask).sum()),
                    on_start=int((first&mask).sum()))
        yield arm,net,info


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(ACTOR/"dev-native-cpu-replay.json")["weights"]==digest(ACTOR/"weights.pt")
    x,a,first,win=bank("cpu")
    net=policy(ACTOR/"weights.pt","cpu")
    assert selection(net,x)==UNITS
    torch.manual_seed(8208)
    q=torch.randn(4096,8,dtype=torch.float64)
    e=torch.randn_like(q).relu()
    y=q.argmax(1)
    for s in SCALES:
        n=int(((q+s*e).argmax(1)!=y).sum())
        t=cutoff(q,e,n)
        assert int(((q+(e-t).relu()).argmax(1)!=y).sum())==n
    checks={k:p for k,_,p in candidates("cpu",x,a,first,win)}
    assert list(checks)==ARMS and checks["fold"]["changed"]==0
    gaps=[abs(v["target"]-v["changed_vs_fold"])for v in checks.values()if "target"in v]
    assert max(gaps)<=2
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,
        n=len(x),max_gap=max(gaps),synthetic=4096,matched=len(gaps)//2))
    print("fold",checks["fold"],"max_gap",max(gaps),"pairs",
          [(checks["scale"+str(i)]["changed"],checks["threshold"+str(i)]["changed"])for i in range(len(SCALES))])


@torch.inference_mode()
def nominate():
    results=[]
    for arm,net,info in candidates("cuda",*bank("cuda")):
        path=OUT/arm/"0"
        cfg=dict(arm=arm,budget=0,synthesis=info,registration=digest(OUT/"registration.json"))
        course.register(path/"config.json",cfg)
        s=head.evaluate(net,path,cfg)
        if arm=="direct":
            assert read(path/"dev/rides.json")==read(ACTOR/"dev/rides.json")
        results.append(dict(arm=arm,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=info,
            **{k:s["probe"][k]["wins"]for k in ("native","d32","d16")}))
    nominees={f'{OUT.name}-{p["arm"]}-0':p for p in results}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate):core.main()
    else: raise SystemExit("Use --check or no arguments")
