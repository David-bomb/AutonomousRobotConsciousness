"""Добавить к двум подготовкам с 49 финишами решения оставшихся девяти нейронов."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_wake48 as core
from service_wake48 import prepared,set_weights,measured,rate_group,forward_step,candidates,policy,state,SOURCE,BANK,ONLINE,ONLINE_COLS,FOLDER,GROUPS
from service_merge48 import greedy

OUT=HERE/"more49"
PREVIOUS="strength49"
BASE=HERE/"drop48"
START={tag:read(BASE/"screening.json")["picks"][tag]for tag in ("minus100","minus50")}
REST=[u for u in core.UNITS if all(u!=c["unit"]for c in START["minus100"])]
LEVELS=(1,3,6)

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_wake48.py","service_drop48.py","service_post48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),previous=digest(BASE/"screening.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        sources={k:digest(BASE/k/"0/weights.pt")for k in START},units=REST,groups=GROUPS,levels=LEVELS,rates=core.RATES,
        columns=ONLINE_COLS,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Keep all 56 previous-command weights changed by each preparation of 170. Fit only the nine other units initially silent after first move. For each of three direction groupings use measured first changed action returns of the frozen 144 actor. Score all quantiles in each greedy search round again. Pick up to six disjoint unit and direction groups on 768 parents and report other 192. Original weights and both unchanged preparations as controls. GRPO on service columns. No dev observations used for fitting. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def options(z,group):
    return [c for c in candidates(z,group) if c["unit"] in REST]

def parent(z,k):
    folder=BASE/k/"0"
    net=policy(folder/"weights.pt",z["x"].device)
    return net.head(z["x"])

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    z=prepared("cpu")
    assert len(REST)==len(set(REST))==9
    checks={}
    for k,start in START.items():
        folder=BASE/k/"0"
        assert read(folder/"dev-native-cpu-replay.json")["weights"]==digest(folder/"weights.pt")
        assert read(folder/"summary.json")["dev"]==49 and not set(REST)&{p["unit"]for p in start}
        init=policy(SOURCE/"weights.pt","cpu")
        set_weights(init,start)
        assert all(torch.equal(v,init.state_dict()[key])for key,v in state(folder).items())
        q=parent(z,k)
        checks[k]={}
        for group in GROUPS:
            cases=options(z,group)
            assert len(cases)==len(GROUPS[group])*len(core.RATES)*9
            probes=[p for p in cases if p["unit"]==REST[0] and p["rate"]==.2]
            pred=q
            for c in probes:pred=forward_step(z,pred,[c])[0]
            net=policy(SOURCE/"weights.pt","cpu")
            set_weights(net,start+probes)
            out=net.head(z["x"])
            assert torch.equal(out[z["at"]],z["q"][z["at"]])
            assert torch.allclose(pred,out,atol=2.e-5,rtol=0.)
            stats,reward=measured(z,out[None])
            assert torch.equal(reward[0],greedy(out,z["a"],z["idx"],z["r"]))
            checks[k][group]=dict(cases=len(cases),error=float((pred-out).abs().max()),proxy=stats.tolist())
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),verified=checks,fit=768,unused=192,
        first_unchanged=True,units=REST))
    print(checks,flush=True)

@torch.inference_mode()
def screening():
    file=OUT/"screening.json"
    if file.exists():return read(file)
    z=prepared("cuda")
    paths={}
    picks={"direct":[],**START}
    for k,start in START.items():
        initial=parent(z,k)
        for group in GROUPS:
            name=k+group
            q=initial
            prev=measured(z,q[None])[0][0,:4].tolist()
            seq=[]
            path=[]
            remaining=options(z,group)
            for level in range(1,max(LEVELS)+1):
                if not remaining:break
                table=rate_group(z,q,remaining)
                winner=max(table,key=lambda p:p["fit"])
                c=winner["candidate"]
                record=dict(candidates=table,choice=c,before=prev)
                path.append(record)
                if winner["fit"]<=prev:break
                test=policy(SOURCE/"weights.pt","cuda")
                set_weights(test,start+seq+[c])
                observed=test.head(z["x"])
                assert torch.allclose(observed,forward_step(z,q,[c])[0],atol=2.e-5,rtol=0.)
                exact=measured(z,observed[None])[0][0,:4].tolist()
                record["actual"]=exact
                if exact<=prev:break
                q=observed
                prev=exact
                seq.append(c)
                remaining=[p for p in remaining if (p["unit"],p["g"])!=(c["unit"],c["g"])]
                if level in LEVELS:picks[name+str(level)]=start+seq
            if seq and len(seq)not in LEVELS:picks[name+str(len(seq))]=start+seq
            paths[name]=path
    course.register(file,dict(paths=paths,picks=picks,registration=digest(OUT/"registration.json")))
    return read(file)

def main():
    with patch.object(core,"OUT",OUT),patch.object(core,"PREVIOUS",PREVIOUS),patch.object(core,"register",register),patch.object(core,"screening",screening):
        core.main()

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
