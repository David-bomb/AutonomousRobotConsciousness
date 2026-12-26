"""Можно ли обучить поправку для первого шага отдельно по каждой из восьми клеток окна."""
from collections import Counter
import itertools
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE,course,digest,read,SEED
from frontier_data import FOLDER
from service_radial47 import policy,ONLINE
from service_context71_v2 import data,ACTOR,TAG,UNIT,ROOT,BANK,OUT as PROBE
from service_postcredit48_v2 import data_of
from service_firstgreedy48 import stats
from service_startdelta49 import ONLINE_COLS
from service_skills46_training import service
import service_head_training as head
import service_skillshift48 as core

OUT=HERE/"cellstart49"
PREVIOUS="startexpect49"
CELLS=(0,1,2,3,5,6,7,8)
LIMITS=(0,1,2,4,8,12,16,24,3072)
SCALE=1.
FILES=("service_start49_training","service_start49","service_context71_v2","service_postcredit48_v2",
       "service_firstgreedy48","service_head_training","service_skills46_training","service_skillshift48",
       "service_window_training","service_radial47","own_grpo_transfer","pooled_groups","objectives","night")


def register():
    reg=read(PROBE/"registration.json")
    assert reg["actor"]==digest(ACTOR/"weights.pt") and reg["code"]==digest(HERE/"service_context71_v2.py")
    assert reg["bank"]==digest(ROOT/TAG/"result.json") and reg["probe"]==digest(BANK/"0/result.json")
    assert reg["same"]==digest(HERE/"initial-consistency/212/online.json")
    assert read(PROBE/"result.json")["registration"]==digest(PROBE/"registration.json")
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=reg["actor"],
        code={f+".py":digest(HERE/(f+".py"))for f in FILES},initial=reg["bank"],probe=digest(PROBE/"result.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),skills_val=digest(core.SKILLS/"validation.json"),
        cells=CELLS,limits=LIMITS,unit=UNIT,scale=SCALE,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Phase 170 minus100, no compression. Fit the magnitude of the +1 response of unit 71 to "
        "one visible neighbor at a time. Enumerate 0 or 1 for each observed symbol on the training parents. "
        "Only first-layer weights; 623 gets +1 and unselected symbols get -1. After any attempt the correction "
        "is never positive. Confirm no later logit change on 41981 independent training views; no general claim "
        "about unseen states. Optimize summed first-decision return on native or all four rotations of 768 parents. "
        "Break ties by more wins, fewer losses, fewer changed actions, then fewer selected symbols. Take best "
        "per cell for four rotations, and best across cells for each loss limit in native and four. Include "
        "unconditional shift and original actor. Continue all distinct proposals with GRPO on column 623 only. "
        "Second seed when above 48. Stop only at verified 50.")
    course.register(OUT/"registration.json",spec)


def make(device,spec):
    net=policy(ACTOR/"weights.pt",device).requires_grad_(False)
    if spec is not None:
        w=net.head[0].weight
        w[UNIT,623]+=SCALE
        cell,symbols=spec
        if cell>=0:
            omitted=[552+7*cell+j for j in range(7) if j not in symbols]
            w[UNIT,omitted]-=SCALE
    return net


def inputs(device):
    z=data(device)
    old,_,_=data_of(0)
    later=old["head"][old["step"]>0].to(device)
    net=make(device,None)
    assert len(later)==41981 and (later[:,623]==0).all()
    assert net.head[0](later)[:,UNIT].max()<-10.
    x=z["x"][:,552:615].reshape(-1,9,7)
    assert (x.sum(2)==1).all() and (x>=0).all() and (x<=1).all()
    z["later"]=later
    z["ref"]=net.head(later)
    z["symbol"]=x.argmax(2)
    full=make(device,(-1,[])).head(z["x"])
    raw=z["q"]+((z["h"]+SCALE).relu()-z["h"].relu())[:,None]*z["w"]
    assert torch.allclose(full,raw,atol=2.e-5,rtol=0.)
    z["full"]=full
    return z


def candidates(z,mask):
    choices=[]
    for c in CELLS:
        codes=sorted(z["symbol"][mask,c].unique().tolist())
        for n in range(1,len(codes)):
            for symbols in itertools.combinations(codes,n):choices.append((c,list(symbols)))
    return choices


def eval_fast(z,spec):
    if spec is None:return z["q"]
    cell,symbols=spec
    if cell<0:return z["full"]
    selected=torch.zeros(7,dtype=torch.bool,device=z["x"].device)
    selected[symbols]=True
    return torch.where(selected[z["symbol"][:,cell],None],z["full"],z["q"])


def report(z,q):
    return {f"{level}-{part}":stats(z,q[None],mask&m)[0].tolist()
            for level,mask in (("native",z["native"]),("four",torch.ones_like(z["fit"])))
            for part,m in (("fit",z["fit"]),("unused",~z["fit"]))}


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    z=inputs("cpu")
    full=report(z,z["full"])
    assert full["four-fit"][1:]==[1217.,-33.,-244.]
    assert full["four-unused"][1:]==[298.,-8.,-71.]
    opts=candidates(z,z["fit"])
    assert all(any(e[0]==c for e in opts)for c in CELLS)
    tests=[]
    for spec in [None,(-1,[])]+[next(e for e in opts if e[0]==c)for c in CELLS]:
        net=make("cpu",spec)
        expected=eval_fast(z,spec)
        q=net.head(z["x"])
        err=float((q-expected).abs().max())
        assert err<2.e-5 and torch.equal(expected.argmax(1),q.argmax(1))
        assert torch.equal(net.head(z["later"]),z["ref"])
        tests.append(dict(spec=spec,error=err))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),tests=tests,full=full,
        candidates=len(opts),later=len(z["later"])))
    print("verified",len(opts),len(tests),full)


def screen(z,level,mask):
    specs=candidates(z,mask)
    settings=[]
    for start in range(0,len(specs),32):
        q=torch.stack([eval_fast(z,spec)for spec in specs[start:start+32]])
        settings.extend(stats(z,q,mask).tolist())
    assert len(specs)==len(settings)
    def score(i):return (*settings[i],-len(specs[i][1]))
    def select(eligible):
        return max(eligible,key=score,default=None)
    selected={}
    if level=="four":
        for c in CELLS:selected["cell"+str(c)]=select(i for i,s in enumerate(specs)if s[0]==c)
    for k in LIMITS:selected[level+str(k)]=select(i for i,s in enumerate(settings)if -s[2]<=k)
    return dict(specs=specs,scores=settings,selected=selected)


@torch.inference_mode()
def nominate():
    z=inputs("cuda")
    screens={}
    choices={"direct":None,"bias":(-1,[])}
    aliases={}
    for name,keep in (("four",z["fit"]),("native",z["fit"]&z["native"])):
        s=screen(z,name,keep)
        screens[name]=s
        for tag,i in s["selected"].items():
            if i is None:continue
            spec=s["specs"][i]
            alias=next((k for k,v in choices.items()if v==spec),None)
            if alias is None:choices[tag]=spec
            aliases[tag]=alias or tag
    course.register(OUT/"screening.json",dict(registration=digest(OUT/"registration.json"),
        screens=screens,choices=choices,aliases=aliases))
    results=[]
    for tag,v in choices.items():
        net=make("cuda",v)
        q=net.head(z["x"])
        assert torch.equal(net.head(z["later"]),z["ref"])
        assert torch.equal(q.argmax(1),eval_fast(z,v).argmax(1))
        details=report(z,q)
        folder=OUT/tag/"0"
        cfg=dict(arm=tag,budget=0,synthesis=v,train=details,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        s=head.evaluate(net,folder,cfg)
        if tag=="direct":assert read(folder/"dev/rides.json")==read(ACTOR/"dev/rides.json")
        results.append(dict(arm=tag,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=details,
            **service(folder),**{h:s["probe"][h]["wins"]for h in ("native","d32","d16")}))
    nominees={f'{OUT.name}-{p["arm"]}-0':p for p in results}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:
        with patch.multiple(core,OUT=OUT,PREVIOUS=PREVIOUS,register=register,nominate=nominate,ONLINE_COLS=ONLINE_COLS):
            core.main()
    else:raise SystemExit("Use --check or no arguments")
