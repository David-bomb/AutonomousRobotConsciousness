"""Перенос одного исправления через одну связь с известным бинарным признаком."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, course, digest, read, SEED
from frontier_data import FOLDER
from service_radial47 import policy, ONLINE
from service_wake48 import measured
import service_post176 as fresh
import service_skillshift48 as core
from service_skills46_training import service
import service_head_training as head

OUT = HERE/"onecolumn49"
PREVIOUS = "fitdouble49"
TAG = "eachnativefull"
ACTOR = fresh.PARENTS[TAG]
BANK = fresh.OUT/TAG
COLUMNS = [*range(615,623),585,586]
QUANTILES = (0.,.05,.10,.20,.35,.50,.65,.80,.90,.95,1.)
CAP = 18.
EPS = 2.e-4
CHUNK = 64
MODES = ("safe","free")


def register():
    spec = dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(ACTOR/"weights.pt"),
        bank=digest(BANK/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        skills_val=digest(core.SKILLS/"validation.json"),features=COLUMNS,quantiles=QUANTILES,cap=CAP,epsilon=EPS,
        modes=MODES,columns=core.ONLINE_COLS,online=ONLINE,online_lr=.000025,T=.25,G=4,starts=16,epochs=2,
        code={f:digest(HERE/f) for f in ("service_wake48.py","service_skillshift48.py","service_skills46_training.py",
            "service_head_training.py","service_window_training.py","service_post176.py","service_post49.py",
            "service_post48.py","service_radial47.py","service_lesson48.py","own_grpo_transfer.py","night.py",
            "objectives.py","pooled_groups.py")},
        design="On 768 native train parents, find signed scalar changes for one hidden unit at a time that allow a "
        "measured rescue command to overtake the original winner. Sample quantiles of such crossings in each direction "
        "of weight change. Score first changed choice using measured returns under original continuation, zero for "
        "unmeasured alternatives. Compare strict preservation of every action on fit victories with unrestricted ranking. "
        "Select one per binary input, among 128 units. Rank by summed reward, wins, fewer losses and changes, smaller "
        "absolute shift. Verify top selections with actual matrix multiplication. Also combine independent changes by "
        "direction class. Other 192 only diagnostic within train. Evaluate complete frozen policies and continue every "
        "distinct proposal and control with GRPO on service columns. Second seed above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)


def data(device):
    data,(a,b,r),rescue = fresh.verified(TAG)
    net = policy(ACTOR/"weights.pt",device).requires_grad_(False)
    x = data["head"].to(device)
    h = net.head[0](x)
    q = net.head[2](h.relu())
    a = a.to(device)
    r = r.to(device)
    i = data["index"].to(device)
    won = data["won"].to(device)>0
    assert len(x)==44680 and torch.equal(q.argmax(1),a)
    assert torch.allclose(q,data["q"].to(device),atol=2.e-5)
    assert torch.equal(x[:,615:623].sum(1),(data["step"].to(device)>0).float())
    assert torch.all((x[:,COLUMNS]==0)|(x[:,COLUMNS]==1))
    alt = (r>0)&(~won[:,None])
    result = {}
    for c in [624,625,626]+COLUMNS:
        seen = x[:,c]>0
        useful = seen&alt.any(1)
        result[str(c)] = dict(states=int(seen.sum()),rescues=int(useful.sum()),parents=int(i[useful].unique().numel()),
            alternatives=int(alt[seen].sum()))
    assert result["624"]["rescues"]==0 and result["625"]["rescues"]==1113 and result["626"]["rescues"]==106
    orig = r.new_zeros(960)
    orig.scatter_add_(0,i,r[torch.arange(len(a),device=device),a])
    assert (orig>0).sum()==389 and torch.equal(won,orig[i]>0) and alt.sum()==1419
    return dict(x=x,h=h,w=net.head[2].weight.T.contiguous(),q=q,a=a,r=r,idx=i,won=won,alt=alt,orig=orig,
        fit=(i%5!=0),counts=result,net=net)


def options(z,c,units=None):
    use = z["fit"]&(z["x"][:,c]>0)
    j,v = torch.where(z["alt"]&use[:,None])
    if not len(j):
        return []
    q,a,w = z["q"],z["a"],z["w"]
    gap = q[j,a[j]]-q[j,v]+EPS
    slope = (w[:,v]-w[:,a[j]]).T
    # q_alt - q_greedy gains slope * (ReLU(h+delta)-ReLU(h)).
    h = z["h"][j]
    amount = gap[:,None]/slope
    d = amount+(-h).relu()
    valid = (h.relu()+amount>=0)&torch.isfinite(d)&(d.abs()<=CAP)
    raw = torch.where(valid,d,torch.nan).T.cpu().tolist()
    choices = []
    for k in range(128) if units is None else units:
        for sign in (-1,1):
            values = sorted(v*sign for v in raw[k] if sign*v>0)
            if values:
                for pos in sorted({round(t*(len(values)-1)) for t in QUANTILES}):
                    choices.append([c,k,sign*values[pos]])
    return choices


def subset(z,c):
    use = z["x"][:,c]>0
    return {key:z[key][use] for key in ("q","h","a","r","idx","won","fit")}


def predict(z,sub,candidates):
    u = torch.tensor([p[1] for p in candidates],device=z["x"].device)
    d = z["x"].new_tensor([p[2] for p in candidates])
    h = sub["h"][:,u].T
    return sub["q"][None]+((h+d[:,None]).relu()-h.relu())[:,:,None]*z["w"][u,None,:]


def rates(z,sub,q):
    # Only the rows with active feature can change. Restore the full original return if none did.
    idx,a,r = sub["idx"],sub["a"],sub["r"]
    n=len(idx)
    j=torch.arange(n,device=idx.device)
    choice=q.argmax(2)
    first=torch.full((len(q),960),n,dtype=torch.long,device=idx.device)
    first.scatter_reduce_(1,idx.expand(len(q),n),torch.where(choice!=a[None],j[None],n),reduce="amin")
    safe=first.clamp(max=n-1)
    orig=z["orig"]
    reward=torch.where(first<n,r[safe,choice.gather(1,safe)],orig[None])
    fit=torch.arange(960,device=idx.device)%5!=0
    score=reward[:,fit].double().sum(1)
    won=(reward[:,fit]>0).sum(1)
    loss=((reward[:,fit]==0)&(orig[None,fit]>0)).sum(1)
    hold=(reward[:,~fit]>0).sum(1)
    changed=(first[:,fit]<n).sum(1)
    touched=((first[:,fit]<n)&(orig[None,fit]>0)).sum(1)
    return torch.stack([score,won,-loss,-changed,hold,touched],dim=1)


def apply(net,edits):
    assert len({c for c,u,d in edits})==len(edits)
    for c,u,d in edits:
        assert c in COLUMNS and 0<=u<128 and abs(d)<=CAP
        net.head[0].weight[u,c]+=d


def exact(z,edits):
    w = z["net"].head[0].weight
    base = w.clone()
    try:
        apply(z["net"],edits)
        q = z["net"].head(z["x"])
        assert torch.equal(q[z["x"][:,623]>0],z["q"][z["x"][:,623]>0])
        return rates(z,z,q[None])[0].tolist()
    finally:
        w.copy_(base)


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    z = data("cpu")
    top = {}
    before = exact(z,[])
    for c in COLUMNS:
        seq = options(z,c)
        if not seq:
            top[str(c)] = dict(cases=0)
            continue
        sub = subset(z,c)
        assert before==rates(z,sub,sub["q"][None])[0].tolist()
        samples = [seq[i] for i in sorted({0,len(seq)//2,len(seq)-1})]
        pred = predict(z,sub,samples)
        fast = rates(z,sub,pred).tolist()
        err = 0.
        for change,record in zip(samples,fast,strict=True):
            actual = exact(z,[change])
            net = policy(ACTOR/"weights.pt","cpu")
            apply(net,[change])
            full = net.head(z["x"])
            values = measured(z,full[None])[0][0].tolist()
            assert values==actual[:5] and record==actual
            assert torch.equal(full[z["x"][:,c]==0],z["q"][z["x"][:,c]==0])
            sample_err = float((full[z["x"][:,c]>0]-pred[samples.index(change)]).abs().max())
            err = max(err,sample_err)
            assert sample_err<2.e-5
        top[str(c)]=dict(cases=len(seq),error=err)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),before=before,
        counts=z["counts"],scores=top))
    print("checked",before,sum(x["cases"] for x in top.values()),"candidates",top)


def screen(z,c):
    file = OUT/"screens"/f"{c}.json"
    reg = digest(OUT/"registration.json")
    if not file.exists():
        proposals = options(z,c)
        sub = subset(z,c)
        records = []
        for j in range(0,len(proposals),CHUNK):
            q = predict(z,sub,proposals[j:j+CHUNK])
            records.extend(rates(z,sub,q).tolist())
        assert len(proposals)==len(records)
        used = {}
        selected = {}
        base = exact(z,[])
        for mode in MODES:
            eligible = [i for i,r in enumerate(records) if r[:4]>base[:4] and (mode=="free" or r[5]==0)]
            order = sorted(eligible,key=lambda i:(records[i][:4],-abs(proposals[i][2])),reverse=True)
            selected[mode] = []
            for i in order[:16]:
                if str(i) not in used:
                    used[str(i)] = exact(z,[proposals[i]])
                now = used[str(i)]
                if now[:4]>base[:4] and (mode=="free" or now[5]==0):
                    selected[mode] = proposals[i]
                    break
        course.register(file,dict(registration=reg,proposals=proposals,scores=records,verified=used,picks=selected))
    rec = read(file)
    assert rec["registration"]==reg
    return rec["picks"]


@torch.inference_mode()
def nominate():
    z = data("cuda")
    screens = {c:screen(z,c) for c in COLUMNS}
    groups = {f"x{c}":[c] for c in COLUMNS}
    groups.update(axial=COLUMNS[:4],diagonal=COLUMNS[4:8],moves=COLUMNS[:8],stations=COLUMNS[-2:],all=COLUMNS)
    proposed = {"direct":[]}
    for mode in MODES:
        for name,cols in groups.items():
            edits = [screens[c][mode] for c in cols if screens[c][mode]]
            if edits and (mode=='free' or exact(z,edits)[5]==0):
                proposed[mode+name] = edits
    distinct = {}
    aliases = {}
    for key,edits in proposed.items():
        name = distinct.setdefault(tuple(tuple(p) for p in edits),key)
        aliases[key] = name
    course.register(OUT/"screening.json",dict(registration=digest(OUT/"registration.json"),proposed=proposed,aliases=aliases,
        screens={str(c):digest(OUT/"screens"/f"{c}.json") for c in COLUMNS}))
    results = []
    for arm in distinct.values():
        edits = proposed[arm]
        predicted = exact(z,edits)
        if arm.startswith("safe"):
            assert predicted[5]==0
        # Independently chosen columns can overlap (e.g. service and previous direction).
        folder = OUT/arm/"0"
        net = policy(ACTOR/"weights.pt","cuda").requires_grad_(False)
        apply(net,edits)
        cfg = dict(arm=arm,budget=0,synthesis=edits,first_change=predicted,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        s = head.evaluate(net,folder,cfg)
        if arm=="direct":
            assert read(folder/"dev/rides.json")==read(ACTOR/"dev/rides.json")
        results.append(dict(arm=arm,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=edits,
            first_change=predicted,**service(folder),**{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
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
