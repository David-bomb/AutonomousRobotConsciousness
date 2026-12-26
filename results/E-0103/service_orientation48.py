"""Восемь ориентаций одного Navigator через веса. Смешивание только выровненных весов."""
from pathlib import Path
import sys
import torch
import numpy as np
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_head_training as head
import service_window_training as window
from service_radial47 import policy,state,TARGET,ONLINE
from service_start48 import SOURCE
from frontier_data import FOLDER
from service_lesson48 import PARAMS
from service_orient48 import validate,orient,mean,blend,permute

OUT=HERE/"orientation48"
PREVIOUS="repeatlesson48"
ONLINE_COLS=PARAMS["service"]
KEYS={("direct" if k==0 else f"turn{k}"):(1,k,1.) for k in range(8)}
for part in (.0025,.01,.025,.10):
    for order in (4,8):KEYS[f"mean{order}p{int(part*10000)}"]=(order,0,part)

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f) for f in ("service_orient48.py","service_peer_directions48.py","service_lesson48.py","orientation_ties.py",
            "rotation_probe.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        evidence=digest(HERE/"peer-directions48/result.json"),keys=KEYS,columns=ONLINE_COLS,
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Produce ordinary frozen networks from GRPO 144 by permuting kernels, inputs and outputs, sign changes and translation for absolute positions. No change of environment or input at evaluation. Exact correspondence to rotated input only claimed for axes divisible by 4, elsewhere the asymmetric pooling bins differ. Compare eight orientations with eight blends toward aligned C4 or D4 average. Fit no permutations on evaluation. GRPO on service columns. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def pack(root,checks):
    variants=[orient(root,g)for g in range(8)]
    aligned=[permute(w,[np.array(p) for p in checks[str(g)]["order"]])for g,w in enumerate(variants)]
    avg={order:mean(aligned[:order])for order in (4,8)}
    return {key:variants[g]if order==1 else blend(root,avg[order],alpha) for key,(order,g,alpha)in KEYS.items()}

def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    checks={str(k):v for k,v in validate(SOURCE).items()}
    assert len(KEYS)==16
    root=state(SOURCE)
    net=policy(SOURCE/"weights.pt","cpu")
    variants=pack(root,checks)
    for k,w in variants.items():
        net.load_state_dict(w)
        assert all(t.shape==root[n].shape and torch.isfinite(t).all()for n,t in w.items())
        assert (k=="direct")==all(torch.equal(t,root[n])for n,t in w.items())
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),orientations=checks,models=len(variants)))
    print("heads",len(variants),"max divisible error",max(t["exact_bins_error"]for t in checks.values()),"max uneven error",max(t["uneven_bins_error"]for t in checks.values()),flush=True)

def nominate():
    states=pack(state(SOURCE),read(OUT/"check.json")["orientations"])
    results=[]
    for tag in KEYS:
        folder=OUT/tag/"0"
        cfg=dict(arm=tag,budget=0,synthesis=KEYS[tag],registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        net=policy(SOURCE/"weights.pt","cuda")
        net.load_state_dict(states[tag])
        s=head.evaluate(net,folder,cfg)
        if tag=="direct":
            assert s["dev"]==48 and read(folder/"dev/rides.json")==read(SOURCE/"dev/rides.json")
        results.append(dict(arm=tag,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=KEYS[tag],
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    nominees={f'{OUT.name}-{p["arm"]}-0':p for p in results}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/PREVIOUS/"complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(head.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>48:
            for b in ONLINE:
                for tag in dict.fromkeys((f"{OUT.name}-direct-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
