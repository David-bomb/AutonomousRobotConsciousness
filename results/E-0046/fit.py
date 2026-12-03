"""Fit conditional quantiles with one uniformly sampled geometry per training item."""
import argparse
import hashlib
import json
import numpy as np
import torch
from common import HERE, ROOT, RUNS, TRAIN, Z, append, bank, sha, write
from policy_impl import Quantiles, RANKS


PANELS=ROOT/"results/E-0035/runs/P01"
INDEX_SHA="01dc4cab70cbca02c034ba0872e8ea13328d38f3f9943a05ecc7a0e24d21b028"
SPLIT_SHA="86c93dad6f2b30b90f22f72e8d754477c90b693ccc55734dc7506497f993fe89"


def collect(out):
    if sha(PANELS/"index.json")!=INDEX_SHA or sha(Z/"split.json")!=SPLIT_SHA:
        raise ValueError("unapproved panel set or split")
    bank_rows={r["name"]:r for r in bank(TRAIN)}
    split=json.loads((Z/"split.json").read_text(encoding="utf-8"))
    names=split["cases"];held=set(split["held"])
    tune=set()
    for family in sorted({bank_rows[n]["family"] for n in names}):
        opts=[n for n in names if n not in held and bank_rows[n]["family"]==family]
        tune.update(sorted(opts,key=lambda n:hashlib.sha256(("46001/"+n).encode()).digest())[:10])
    fit=set(names)-held-tune
    if (len(fit),len(tune),len(held))!=(800,100,100):raise ValueError("geometry split mismatch")
    write(out/"split.json",dict(fit=sorted(fit),tune=sorted(tune),held=sorted(held)))
    rows=[];total=0
    for info in json.loads((PANELS/"index.json").read_text(encoding="utf-8")):
        i=info["i"];name=names[i];source=PANELS/f"panel-{i:04}.npz"
        if sha(source)!=info["sha"] or info["held"]!=(name in held):raise ValueError(source)
        if name in held:continue
        features=[];truth=[]
        with np.load(source) as z:
            for idx in range(info["n"]):
                features.append(z[f"{idx}p"]);truth.append(z[f"{idx}x"])
        if not features:raise ValueError(name)
        x=np.concatenate(features);y=np.concatenate(truth)
        if (y<x[:,0]-1e-4).any() or (y>x[:,2]+1e-4).any():raise ValueError("invalid geodesic bounds")
        dest=out/f"case-{i:04}.npz";np.savez_compressed(dest,x=x,y=y)
        total+=len(y)
        rows.append(dict(name=name,file=dest.name,role="fit" if name in fit else "tune",n=len(y),sha=sha(dest)))
    write(out/"index.json",rows)
    write(out/"ready.json",dict(geometries=len(rows),pairs=total,source=INDEX_SHA,index=sha(out/"index.json")))


def pinball(net,x,y):
    pred=net(x).log1p()
    error=y.float().log1p().unsqueeze(-1)-pred
    q=torch.tensor(RANKS,device=x.device)
    return torch.maximum(q*error,(q-1)*error).mean(-1)


def optimize(tag,out):
    base=RUNS/"Q01d";rows=json.loads((base/"index.json").read_text(encoding="utf-8"))
    ready=json.loads((base/"ready.json").read_text(encoding="utf-8"))
    if sha(base/"index.json")!=ready["index"]:raise ValueError("modified data index")
    x=[];y=[];offset=[0];fit=[];tune=[]
    for i,r in enumerate(rows):
        path=base/r["file"]
        if sha(path)!=r["sha"]:raise ValueError(path)
        with np.load(path) as a:
            x.append(a["x"]);y.append(a["y"])
        offset.append(offset[-1]+len(y[-1]))
        (fit if r["role"]=="fit" else tune).append(i)
    x=np.concatenate(x);y=np.concatenate(y);offset=np.asarray(offset)
    torch.manual_seed(46001);rng=np.random.default_rng(46001)
    net=Quantiles().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    start=1
    if tag=="Q01t":
        chk=torch.load(RUNS/"Q01p/resume.pt",map_location="cuda",weights_only=True)
        net.load_state_dict(chk["net"]);opt.load_state_dict(chk["opt"])
        rng.bit_generator.state=chk["rng"];start=2
    best=float("inf")
    write(out/"inputs.json",dict(code=sha(HERE/"fit.py"),data=ready["index"],gpu=torch.cuda.get_device_name(),seed=46001))
    for step in range(start,2 if tag=="Q01p" else 3001):
        ids=rng.choice(fit,512);samples=rng.integers(offset[ids],offset[ids+1])
        a=torch.as_tensor(x[samples],device="cuda");b=torch.as_tensor(y[samples],device="cuda")
        if tag=="Q01p":
            before=[p.detach().clone() for p in net.parameters()];old=net(a).detach()
        opt.zero_grad();loss=pinball(net,a,b).mean();loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),2.));opt.step()
        if tag=="Q01p":
            with torch.no_grad():
                dw=max(float((p-q).abs().max()) for p,q in zip(net.parameters(),before))
                predicted=net(a)
                active=a[:,2]>a[:,0]
                dp=float((predicted[active]-old[active]).abs().max())
                identity=a[:1].clone()
                identity[:,:3]=0.
                zero=bool((net(identity)==0).all())
                ordered=bool((predicted[:,1:]>=predicted[:,:-1]).all())
                bounded=bool(((predicted>=a[:,:1])&(predicted<=a[:,2:3])).all())
            write(out/"pilot.json",dict(weights=dw,quantiles=dp,gradient=grad,active=int(active.sum()),ordered=ordered,
                  bounded=bounded,identity_zero=zero,loss=float(loss.detach()),peak=torch.cuda.max_memory_reserved()))
            if min(dw,dp,grad)<=0 or not np.isfinite(grad) or not (ordered and bounded and zero):
                raise ValueError("failed supervised quantile pilot")
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"resume.pt")
        elif step%100==0:
            report=dict(step=step,loss=float(loss.detach()))
            if step%1000==0:
                errors=[]
                with torch.no_grad():
                    for i in tune:
                        costs=[]
                        for k in range(offset[i],offset[i+1],1024):
                            end=min(k+1024,offset[i+1])
                            costs.extend(pinball(net,torch.as_tensor(x[k:end],device="cuda"),
                                                 torch.as_tensor(y[k:end],device="cuda")).cpu().tolist())
                        errors.append(np.mean(costs))
                report["tune"]=float(np.mean(errors))
                if report["tune"]<best:
                    best=report["tune"];torch.save(net.state_dict(),out/"frozen.pt")
                    write(out/"selection.json",report)
            append(out/"updates.jsonl",report)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("tag",choices=("Q01d","Q01p","Q01t"))
    tag=parser.parse_args().tag;out=RUNS/tag;out.mkdir(parents=True,exist_ok=False)
    if tag=="Q01d":collect(out)
    else:optimize(tag,out)


if __name__=="__main__":main()
