"""Первое решение до видимости, ближайшая развилка или непосредственный выбор сервиса на отдельном банке."""
from contextlib import contextmanager
from pathlib import Path
import sys
import numpy as np
import torch
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import service_head_training as head
import service_window_training as window
from service_head_training import ONLINE,TARGET
from service_extra46_choices import OUT as TRIAL,SOURCE
from service_extra46 import rows,BANK,OUT as DIAG
from service_window_returns import target
from frontier_data import FOLDER
from service_window_training import state
from service_leaf_training import policy
from retry_candidates import rides

OUT=HERE/"skills46-training"
ARMS={"first":0,"closest":1,"near":2}
STEPS=(128,512,2048)
BETA=8
COLUMNS=list(range(548,552))+[552+7*i+j for i in range(9) if i!=4 for j in (5,6)]
LR=.0001

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),columns=COLUMNS,
        source=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        supplemental=digest(BANK/"train.json"),service_validation=digest(BANK/"validation.json"),
        code={f:digest(HERE/f) for f in ("service_extra46_choices.py","service_extra46.py","retry_candidates.py","service_head_training.py","service_window_returns.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,beta=BETA,batch=96,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Frozen parent 46. Prepare on additional service bank train only. Matched draws from first or closest observed fork before seeing a station on the same 737 train parents. Separate comparison with 367 train parents allowing immediate service or another move. Fixed 20 input columns: public service distances and availability flags plus 16 adjacent F/R indicators. No direct or indirect action mask, private inputs or calculated route. Categorical CE on probabilities tilted by observed return. Evaluation includes separate service validation 200. Direct control and per-arm best by service validation mandatory/total then held native40 and earlier, also best dev/stage/earlier. Common ordinary GRPO, repeat best and direct if online >46 with seed+1, stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def load():
    src=read(TRIAL/"result.json")
    assert digest(TRIAL/"registration.json")==src["registration"] and digest(TRIAL/"data.npz")==src["data"]
    assert read(TRIAL/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    with np.load(TRIAL/"data.npz",allow_pickle=False) as t:
        x,q,r=map(torch.from_numpy,(t["head"],t["q"],t["r"]))
        opts={k:np.flatnonzero(t["flags"][:,i]) for k,i in ARMS.items()}
        assert np.array_equal(t["tasks"][opts["first"]],t["tasks"][opts["closest"]])
    assert x.shape==(1488,627) and q.shape==r.shape==(1488,8)
    a=q.argmax(1)
    good=r[torch.arange(len(x)),a]>0
    assert [len(opts[k]) for k in ARMS]==[737,737,367]
    return dict(head=x,q=q,rewards=r,action=a,won=good.long(),rescue=(~good)&(r.max(1).values>0)),opts

def sample(rng,opts,arm):
    return rng.choice(opts[arm],size=96)

def fresh(x):
    return window.limit(policy(SOURCE/"weights.pt","cpu"))

@contextmanager
def restrict():
    with patch.object(window,"COLUMNS",COLUMNS),patch.object(head,"OUT",OUT),patch.object(head,"LEADER",SOURCE),patch.object(head,"LR",LR),patch.object(head,"ARMS",{k:(0,False) for k in ARMS}),patch.object(head,"draw",sample),patch.object(head,"fresh",fresh),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        yield

def check():
    torch.set_num_threads(1)
    z,opts=load()
    x=z["head"]
    t=target(z["q"],z["rewards"],BETA)
    train=rows("train")
    val=rows("validation")
    assert len(train)==1000 and len(val)==200
    assert not {p["geometry"] for p in train}&{p["geometry"] for p in val}
    assert len(set(COLUMNS))==20 and not x[opts["first"]][:,COLUMNS[4:]].any()
    assert not x[opts["closest"]][:,COLUMNS[4:]].any()
    assert (x[opts["near"]][:,COLUMNS[4:]].sum(1)>0).all()
    assert torch.allclose(t.sum(1),torch.ones(len(x)))
    assert torch.all((t*z["rewards"]).sum(1)>=(target(z["q"],z["rewards"],0)*z["rewards"]).sum(1)-1.e-6)
    rngs={k:np.random.default_rng(SEED) for k in ARMS}
    for _ in range(500):
        a,b,c=[sample(rngs[k],opts,k) for k in ARMS]
        assert np.array_equal(np.searchsorted(opts["first"],a),np.searchsorted(opts["closest"],b))
    changed={}
    with restrict():
        for k,idx in zip(ARMS,(a,b,c)):
            net=fresh(x)
            assert torch.equal(net.head(x).argmax(1),z["action"])
            adam=torch.optim.Adam(net.parameters(),lr=LR)
            sd={m:v.clone() for m,v in net.state_dict().items()}
            head.objective(net.head(x[idx]),t[idx]).backward()
            adam.step()
            changed[k]=window.diff(sd,net.state_dict())
            assert 0<changed[k]<=2560
            if k!="near":assert changed[k]<=512
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,views=len(x),
        matched_draws=500*96,service_held=len(val),direct=digest(DIAG/"validation/result.json")))
    print(read(OUT/"check.json"),flush=True)

@torch.inference_mode()
def service(folder):
    saved=folder/"service-assessment.json"
    h=digest(folder/"weights.pt")
    if not saved.exists():
        net=policy(folder/"weights.pt","cpu")
        val=rows("validation")
        results=[t for j in range(0,len(val),20) for t in rides(net,val[j:j+20],0.,SEED)]
        assert len(results)==200 and all(t["name"]==v["name"] for t,v in zip(results,val))
        agg={k:sum(t["success"] for t in results if t["family"]==k) for k in sorted({v["family"] for v in val})}
        course.register(saved,dict(weights=h,bank=digest(BANK/"validation.json"),rides=results,by=agg,
            total=sum(agg.values()),mandatory=sum(agg.values())-agg["svc1-skip"]))
    rec=read(saved)
    val=rows("validation")
    if (rec["weights"]!=h or rec["bank"]!=digest(BANK/"validation.json")
            or len(val)!=200 or len(rec["rides"])!=len(val)):
        raise ValueError(f"Invalid service check: {folder}")
    agg={row["family"]:0 for row in val}
    for record,row in zip(rec["rides"],val,strict=True):
        course.check_ride(record,row,training=True)
        agg[row["family"]]+=record["success"]
    total=sum(agg.values())
    if rec["by"]!=agg or rec["total"]!=total or rec["mandatory"]!=total-agg["svc1-skip"]:
        raise ValueError(f"Service totals differ from stored rides: {folder}")
    return dict(service=rec["total"],mandatory=rec["mandatory"])

def nominate():
    z,opts=load()
    labels=target(z["q"],z["rewards"],BETA).cuda()
    x=z["head"].cuda()
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        s=head.train(arm,step,z,x,opts,[labels])
        folder=OUT/arm/str(step)
        changes=window.diff(state(SOURCE),state(folder))
        assert not step or changes>0
        sv=service(folder)
        if not step:assert sv==dict(service=41,mandatory=16)
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,**sv,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["mandatory"],p["service"],p["native"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'skills46-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def online(tag,p,b,seed):
    s=head.online(tag,p,b,seed)
    if TARGET.exists():return s
    folder=HERE/"runs"/f"grpo-g4-{tag}-s{seed}-elite-transfer"/str(b)
    return dict(**s,**service(folder))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"wide46/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with restrict():
        nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>46:
            for b in ONLINE:
                for tag in dict.fromkeys(("skills46-direct-0",best["origin"])):
                    repeat.append(online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
