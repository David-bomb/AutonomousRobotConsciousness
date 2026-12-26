"""Verify E75 path sampling, rewards, support, pilot probabilities and native PPO updates."""
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import torch
from check_views import expected_names

HERE=Path(__file__).resolve().parent
BR=HERE.parent
RUN=BR/"runs"
sys.path.insert(0,str(BR))
from actor75 import load_head

def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def rows(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]

def pilot_proof(folder,rs,rew,update):
    h=load_head(folder/"initial.pt")
    rng=np.random.default_rng(7502)
    a=np.asarray([int(c) for r in rs for c in r["moves"]])
    centered=np.repeat(rew-rew.mean(),[r["steps"] for r in rs])
    sel=rng.permutation(len(a))[:64]
    with np.load(folder/"batch.npz",allow_pickle=False) as data:
        assert np.array_equal(a[sel],data["actions"]) and np.allclose(centered[sel],data["adv"])
        x,b=[torch.from_numpy(data[key]) for key in ("x","base")]
        actions=torch.from_numpy(a[sel])
        assert (b.gather(1,actions[:,None])>-9999).all()
        lp=h(x,b).log_softmax(-1).gather(1,actions[:,None]).squeeze(1)
        ratio=(lp-torch.from_numpy(data["old"])).exp()
        adv=torch.from_numpy(centered[sel]).float()
        loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
        loss.backward()
        first_gradient=float(sum(p.grad.square().sum() for p in h.parameters()).sqrt())
        error=float((ratio.detach()-1).abs().max())
        assert error<=1e-4 and first_gradient>0 and first_gradient<=update["gradient"]+1e-5
    with torch.inference_mode(),np.load(folder/"proof.npz",allow_pickle=False) as data:
        x,b=[torch.from_numpy(data[key]) for key in ("x","base")]
        before=h(x,b).softmax(-1).numpy()
        after=load_head(folder/"update-001.pt")(x,b).softmax(-1).numpy()
        assert np.allclose(before,data["before"],rtol=0,atol=2e-6) and np.allclose(after,data["after"],rtol=0,atol=2e-6)
        delta=float(np.max(abs(before-after)))
        assert delta>0 and abs(delta-update["physical"])<2e-6
    return dict(first_gradient=first_gradient,ratio_error=error,probability_delta=delta,
                proof_sha256=sha(folder/"proof.npz"),minibatch_sha256=sha(folder/"batch.npz"))

def audit(phase):
    assert phase in ("DP02p-R","DP02p-P","DP02t-R","DP02t-P")
    _,_,plan=expected_names()
    pilot="p-" in phase
    folder=RUN/phase
    log=rows(folder/"episodes.jsonl");updates=rows(folder/"updates.jsonl");summary=read(folder/"result.json")
    n=summary["N"]
    if pilot:
        assert n==16
    else:
        budget=read(RUN/"budget.json")
        secs=sum(read(RUN/("DP02p-"+a)/"result.json")["seconds"] for a in "RP")
        assert n==budget["N"]==max([k for k in (64,128,256,512) if k/16*secs<=1100] or [16])
    assert len(updates)==n//8 and summary["seed"]==(7512 if pilot else 7513)
    assert [r["serial"] for r in log]==list(range(n))
    assert [r["name"] for r in log]==(plan[:16] if pilot else plan[16:16+n])
    assert all(r["steps"]==len(r["moves"])==sum(r["reasons"].values()) and r["success"]==(r["status"]=="SUCCESS") for r in log)
    rew=np.asarray([r["success"]+.15*np.clip((r["start_length"]-r["end_length"])/max(1,r["start_length"]),-1,1)-.001*min(r["steps"],150) for r in log])
    assert np.allclose([r["reward"] for r in log],rew,rtol=0,atol=1e-12)
    proof=pilot_proof(folder,log[:8],rew[:8],updates[0])
    initial=sha(folder/"initial.pt")
    for j,u in enumerate(updates,1):
        ps=log[8*j-8:8*j]
        assert sha(folder/f"update-{j:03}.pt")==u["sha"] and u["episodes"]==j*8
        assert u["steps"]==sum(r["steps"] for r in ps) and u["success"]==sum(r["success"] for r in ps)
        assert u["adam"]==2*((u["steps"]+63)//64)
        assert u["initial_ratio_error"]<=1e-4 and u["peak_reserved"]<=768*2**20
    assert (folder/"half.pt").read_bytes()==(folder/f"update-{n//16:03}.pt").read_bytes()
    assert (folder/"final.pt").read_bytes()==(folder/f"update-{n//8:03}.pt").read_bytes()
    result=dict(phase=phase,episodes=n,commands=sum(r["steps"] for r in log),success=sum(r["success"] for r in log),
                first_batch_proof=proof,adam_steps=sum(u["adam"] for u in updates),gradient_groups=sum(u["gradient"]>0 for u in updates),
                probability_changed_groups=sum(u["physical"]>0 for u in updates),updates=len(updates),
                peak_reserved=max(u["peak_reserved"] for u in updates),device=summary["device"],
                initial_sha256=initial,final_sha256=sha(folder/"final.pt"),log_sha256=sha(folder/"episodes.jsonl"))
    with (HERE/(phase+"-audit.json")).open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
        file.write("\n")
    print(json.dumps(result))

if __name__=="__main__":
    torch.set_num_threads(1)
    audit(sys.argv[1])
