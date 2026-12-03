"""Fit the dense train-only geodesic regressor; select on disjoint T00 geometries."""
import argparse
import json
import traceback

import numpy as np
import torch
import torch.nn.functional as functional

from policy_impl import Distance,HERE
from runs import RUN,shared

BASE=RUN/"E21-L01"
SEED=211702


def metrics(net,parts):
    maes=count=excess=optimal=queries=0
    with torch.inference_mode():
        for info in parts:
            with np.load(BASE/info["file"]) as z:
                x=z["x"];y=z["y"];prefix=z["prefix"];groups=z["g"];front=z["fr"];oracle=z["oracle"]
            pred=np.concatenate([net(torch.as_tensor(x[i:i+2048],dtype=torch.float32,device="cuda")).cpu().numpy()
                                 for i in range(0,len(x),2048)])
            maes+=np.abs(y[front]-pred[front]).sum(dtype=np.float64);count+=int(front.sum())
            score=pred+prefix.astype(np.float32)
            best=np.full(len(oracle),np.inf,np.float32);np.minimum.at(best,groups,score)
            ii=np.flatnonzero(score==best[groups])
            first=np.full(len(oracle),len(x),int);np.minimum.at(first,groups[ii],ii)
            regret=(prefix[first].astype(np.int32)+y[first]-oracle)
            if (regret<0).any():raise ValueError("Invalid negative regret")
            excess+=int(regret.sum());optimal+=int((regret==0).sum());queries+=len(oracle)
    return dict(mae=float(maes/count),frontier_pairs=count,regret=excess/queries,
                optimal_fraction=optimal/queries,queries=queries)


def batch_step(net,opt,x,y,mate,idx):
    ii=np.concatenate((idx,mate[idx]))
    inp=torch.as_tensor(x[ii],dtype=torch.float32,device="cuda")
    target=torch.as_tensor(y[ii],dtype=torch.float32,device="cuda").log1p()
    pred=net(inp).log1p();n=len(idx)
    loss=functional.smooth_l1_loss(pred[:n],target[:n],beta=.10)+.7*functional.smooth_l1_loss(
        pred[:n]-pred[n:],target[:n]-target[n:],beta=.10)
    opt.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
    opt.step()
    return loss.item(),grad.item()


def run(stage):
    out=RUN/("E21-L02P" if stage=="first" else "E21-L02T")
    out.mkdir(parents=True,exist_ok=False)
    try:
        torch.set_num_threads(1);torch.manual_seed(SEED)
        if not torch.cuda.is_available():raise RuntimeError("CUDA required")
        manifests=json.loads((BASE/"summary.json").read_text())
        assert manifests["identity_violations"]==0 and manifests["hold_maps"]==100
        parts=manifests["shards"]
        for info in parts["fit"]+parts["hold"]:
            if shared.digest(BASE/info["file"])!=info["sha256"]:raise ValueError("Supervision hash mismatch")
        shared.save(out/"input.json",dict(code=shared.digest(HERE/"teach.py"),labels=shared.digest(BASE/"summary.json"),
                    split=shared.digest(BASE/"split.json"),policy=shared.digest(HERE/"policy_impl.py"),seed=SEED))
        net=Distance().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001)
        reports={}
        if stage=="remaining":
            first=RUN/"E21-L02P"
            assert shared.digest(first/"state.pt")==json.loads((first/"summary.json").read_text())["state_sha"]
            s=torch.load(first/"state.pt",weights_only=True)
            net.load_state_dict(s["net"]);opt.load_state_dict(s["opt"])
        for epoch in range(1,7):
            order=np.random.default_rng(SEED+epoch).permutation(len(parts["fit"]))
            losses=[]
            for n_shard,shard in enumerate(order):
                with np.load(BASE/parts["fit"][shard]["file"]) as z:x=z["x"];y=z["y"];mate=z["mate"]
                perm=np.random.default_rng(SEED+1000*epoch+int(shard)).permutation(len(y))
                for start in range(0,len(perm),2048):
                    if stage=="remaining" and epoch==1 and n_shard==0 and start==0:continue
                    idx=perm[start:start+2048]
                    if stage=="first":
                        before=[p.detach().clone() for p in net.parameters()]
                        proxy=torch.as_tensor(x[idx],dtype=torch.float32,device="cuda")
                        with torch.no_grad():old=net(proxy)
                        baseline=metrics(net,parts["hold"]);torch.cuda.reset_peak_memory_stats()
                    loss,grad=batch_step(net,opt,x,y,mate,idx)
                    losses.append(loss)
                    if stage=="first":
                        with torch.no_grad():
                            delta=sum((p-q).square().sum() for p,q in zip(net.parameters(),before)).sqrt().item()
                            dmax=(net(proxy)-old).abs().max().item()
                        report=dict(delta=delta,dmax=dmax,grad=grad,loss=loss,cuda=torch.cuda.get_device_name(),
                                    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                                    baseline=baseline)
                        if not(delta>0 and dmax>0 and grad>0) or report["peak_reserved"]>.5*1024**3:
                            shared.save(out/"first-failed.json",report);raise RuntimeError("Teacher pilot threshold")
                        torch.save(dict(net=net.state_dict(),opt=opt.state_dict()),out/"state.pt")
                        report["state_sha"]=shared.digest(out/"state.pt");shared.save(out/"summary.json",report)
                        print(report,flush=True);return
                if torch.cuda.max_memory_reserved()>.5*1024**3:raise RuntimeError("Teacher memory threshold")
            record=dict(epoch=epoch,loss=float(np.mean(losses)),peak_reserved=torch.cuda.max_memory_reserved())
            if epoch in (2,4,6):
                record.update(metrics(net,parts["hold"]));reports[epoch]=record
                torch.save({k:v.cpu() for k,v in net.state_dict().items()},out/f"e{epoch}.pt")
            shared.append(out/"epochs.jsonl",record);print(record,flush=True)
        selected=min(reports,key=lambda e:(reports[e]["regret"],reports[e]["mae"],e))
        shared.save(out/"summary.json",dict(selected=selected,weights_sha=shared.digest(out/f"e{selected}.pt"),results=reports))
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=["first","remaining"])
    run(cli.parse_args().stage)
