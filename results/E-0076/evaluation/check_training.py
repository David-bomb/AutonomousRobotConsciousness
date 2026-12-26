"""Verify E76 fitting and native PPO from recorded open T01 rows, without running a policy in the environment."""
from pathlib import Path
import json
import sys
import hashlib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BR = HERE.parent
RUN = BR / "runs"
sys.path.insert(0, str(BR))
from policy_impl import Network
from check_labels import explicit_names, read, rows, sha

def write(tag, data):
    with (HERE / (tag + "-audit.json")).open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    print(json.dumps(data))

def fit_rows(arm, phases):
    matrices = []
    for phase in phases:
        folder = RUN / phase
        for record in rows(folder / "maps.jsonl"):
            path = folder / (record["name"] + ".npz")
            assert sha(path) == record["sha"]
            with np.load(path, allow_pickle=False) as data:
                inputs = data[arm]
                keep = inputs[:,0,58] > 0
                assert np.array_equal(keep, [r["phase2"] for r in record["labels"]])
                matrices.append(tuple(data[k][keep] for k in (arm, "prior", "legal", "target")))
    return tuple(torch.from_numpy(np.concatenate(group)) for group in zip(*matrices))

def supervised(tag):
    out = {}
    folder = RUN / tag
    for arm in ("graph", "replay"):
        x,b,m,target = fit_rows(arm, ("P-P","P-A"))
        rng = np.random.default_rng(76003)
        sample = np.load(folder / (arm+"-sampling.npz"))["idx"]
        all_indices = rng.integers(len(x), size=(800 if tag=="P-IT" else 1, 128))
        expected = all_indices[1:] if tag=="P-IT" else all_indices
        assert np.array_equal(expected, sample)
        saved = read(folder/"result.json")[arm]
        assert saved["accepted"]==len(x) and saved["weights_sha"]==sha(folder/(arm+".pt"))
        out[arm] = dict(rows=len(x), batches=len(sample), indices_sha=hashlib.sha256(sample.tobytes()).hexdigest(),
                        weights_sha=saved["weights_sha"])
        if tag=="P-IT":
            continue
        idx = sample[0]
        with np.load(folder/(arm+"-panel.npz")) as panel:
            before, after = panel["before"], panel["after"]
            assert np.array_equal(idx, panel["idx"])
        torch.manual_seed(76003)
        net = Network(arm)
        logits = net(x[idx],b[idx],m[idx])
        assert np.max(np.abs(logits.detach().softmax(1).numpy()-before)) < 2e-6
        lp = logits.log_softmax(1)
        ref = b[idx].log_softmax(1)
        loss = -lp.masked_fill(~target[idx], -1e4).logsumexp(1).mean() + .2*(ref.exp()*(ref-lp)).sum(1).mean()
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(net.parameters(),2))
        d = read(folder/(arm+"-delta.json"))
        assert abs(grad-d["gradient"]) < 1e-5 and abs(float(loss.detach())-read(folder/(arm+"-loss.json"))[0]["loss"]) < 1e-5
        net.load_state_dict(torch.load(folder/(arm+".pt"), weights_only=True,map_location="cpu"))
        with torch.no_grad():
            actual=net(x[idx],b[idx],m[idx]).softmax(1).numpy()
        err=float(np.abs(after-actual).max())
        assert err < 2e-6 and np.isclose(np.abs(after-before).max(),d["probability"]) and d["weight"]>0
        out[arm].update(gradient=grad,probability_shift=d["probability"],max_after_error=err)
    assert out["graph"]["indices_sha"] == out["replay"]["indices_sha"]
    write(tag,out)

def ppo(tag):
    names=explicit_names()["rl"]
    rng=np.random.default_rng(76004)
    seeds=rng.integers(2**32,size=200)
    folder=RUN/tag
    total=trainable=wins=0
    details={}
    for i in ([0] if tag=="P-RP" else range(1,20)):
        rr=read(folder/f"episodes-{i+1:02}.json")
        pp=read(folder/f"packet-{i+1:02}.json")
        assert [r["name"] for r in rr]==names[10*i:10*i+10] and len({r["family"] for r in rr})==10
        assert np.array_equal([r["seed"] for r in rr],seeds[10*i:10*i+10])
        returns=[]; acts=[]
        for r in rr:
            n=r["steps"]; k=r["accepted"]; terminal=1. if r["success"] else -.5
            assert len(r["moves"])==n and 0<=k<=n and r["success"]==(r["status"]=="SUCCESS")
            assert abs(terminal-.0005*min(150,n)-r["reward"])<1e-8
            rv=np.empty(n,np.float32)
            val=0.
            for j in reversed(range(n)):
                val=(terminal if j==n-1 else 0.)- .0005*(j<150)+.995*val
                rv[j]=val
            returns.extend(rv[n-k:]); acts.extend(map(int,r["moves"][n-k:]))
        assert pp["trainable"]==len(returns) and pp["steps"]==sum(r["steps"] for r in rr)
        assert np.isclose(pp["average_reward"],np.mean([r["reward"] for r in rr])) and pp["peak_reserved"]<=.45*2**30
        assert pp["finishes"]==sum(r["success"] for r in rr)
        total+=pp["steps"]; trainable+=len(acts); wins+=pp["finishes"]
        if i==0:
            with np.load(folder/"panel.npz") as panel:
                ix=panel["ix"]; before=panel["before"]; after=panel["after"]; old=panel["old"]
                g=torch.Generator().manual_seed(76004)
                assert np.array_equal(ix,torch.randperm(len(acts),generator=g).numpy()[:128])
                assert np.array_equal(panel["actions"],np.array(acts)[ix])
                ret=np.array(returns,np.float64); adv=(ret-ret.mean())/(ret.std()+1e-8)
                adv_err=float(np.abs(adv[ix]-panel["adv"]).max())
                assert adv_err<3e-6
            dd=read(folder/"first-step.json")
            dif=float(np.abs(old-before).max()); shift=float(np.abs(after-before).max())
            assert np.isclose(dif,dd["behavior_discrepancy"],atol=2e-7) and dif<=1e-4
            assert np.isclose(shift,dd["probability"],atol=2e-7) and shift>0 and dd["gradient"]>0 and dd["weight"]>0
            details=dict(first_gradient=dd["gradient"],probability_shift=shift,behavior_error=dif,advantage_error=adv_err)
    assert sha(folder/"frozen.pt")==read(folder/"result.json")["sha"]
    write(tag,dict(maps=10 if tag=="P-RP" else 190,steps=total,trainable=trainable,finishes=wins,**details))

if __name__=="__main__":
    torch.set_num_threads(1)
    tag=sys.argv[1]
    if tag in ("P-IP","P-IT"):
        supervised(tag)
    elif tag in ("P-RP","P-RT"):
        ppo(tag)
    else:
        raise ValueError(tag)
