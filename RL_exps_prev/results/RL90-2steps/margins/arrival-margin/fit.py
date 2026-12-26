"""Train and calibrate the observation-only station and move estimator on the registered corpus."""
from collections import Counter
import gzip
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import arrival_policy as pol
import torch
from torch.nn import functional as F
from banks import HERE,SEED,put,sha

SAMPLES=HERE/"samples"
STEPS=4600


def index_data():
    folder=HERE/"cache"
    folder.mkdir(exist_ok=True)
    logs=[json.loads(p.read_bytes()) for p in sorted(SAMPLES.glob("states-*.json"))]
    assert sum(len(b["maps"]) for b in logs)==3200
    n=sum(b["states"] for b in logs)
    def store(name,typ,shape):
        return np.memmap(folder/(name+".bin"),mode="w+",dtype=typ,shape=(n,*shape))
    features=store("x",np.float16,(8,5,pol.NF))
    signs=store("sign",np.float16,(8,2))
    masks=store("mask",np.uint8,(8,))
    labels=store("labels",np.float16,(8,5,8))
    weights=np.ones(n);valid=np.zeros(n,bool)
    cases=0;offset=0;diagnostics=Counter()
    for batch in logs:
        file=SAMPLES/batch["file"]
        assert sha(file)==batch["sha256"]
        with np.load(file) as z:
            x,sign,mask,y=(z[k] for k in ("x","sign","mask","y"))
        count=len(y);sl=slice(offset,offset+count)
        features[sl]=x;signs[sl]=sign;masks[sl]=mask
        d,pre,post=np.moveaxis(y[:,:,:,:3],-1,0)
        # A concrete reachable station can still be a losing first contact.
        progress=(d<9999)&(d==d.min(axis=1,keepdims=True))
        target=np.stack([pre>=0,pre>=1,pre>=2,post>=1,post>=2,
                np.clip(pre,0,12)/12,np.clip(post,0,12)/12,progress],axis=-1)
        labels[sl]=target
        feasible=(pre>=0).any(1)
        viable_action=(pre>=0).any(2)
        forced_type=feasible[:,:2].any(1)^feasible[:,2:4].any(1)
        fragile=((pre==0)&mask[:,:,None]).any((1,2))
        losing=(~viable_action&mask).any(1)&viable_action.any(1)
        weights[sl]+=2*forced_type+4*losing+1.5*fragile
        diagnostics.update(states=count,single_service_order=int(forced_type.sum()),different_action_feasibility=int(losing.sum()),
                           zero_delay_margin=int(fragile.sum()))
        for row in batch["maps"]:
            k=row["states"]
            if cases%20==19:valid[offset:offset+k]=True
            cases+=1;offset+=k
        assert offset==sl.stop
    for arr in (features,signs,masks,labels):arr.flush()
    return features,signs,masks,labels,weights,valid,diagnostics,logs


def main():
    torch.manual_seed(SEED);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(SEED)
    x,s,m,y,weight,validation,diag,manifest=index_data()
    train=np.flatnonzero(~validation)
    prob=weight[train];prob=prob/prob.sum()
    val=np.flatnonzero(validation)
    sample=rng.choice(val,min(4096,len(val)),replace=False)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=pol.MarginNet().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.002)
    loss_weight=torch.tensor([1.7,1.1,1.2,.7,.8,.65,.55,1.4],device=device)
    def batch(ids):
        return [torch.from_numpy(np.asarray(a[ids],np.float32)).to(device) for a in (x,s,m,y)]
    def loss(xx,ss,mm,yy):
        mask=mm.bool()
        output=net(xx,ss,mask)
        raw=F.binary_cross_entropy_with_logits(output,yy,reduction="none")
        return ((raw*loss_weight).mean(-1)[mask]).mean()
    def score():
        losses=[];correct=np.zeros(8,np.int64);total=0
        with torch.inference_mode():
            for start in range(0,len(sample),128):
                xx,ss,mm,yy=batch(sample[start:start+128]);mask=mm.bool()
                z=net(xx,ss,mask)
                losses.append(float((F.binary_cross_entropy_with_logits(z,yy,reduction="none")*loss_weight).mean(-1)[mask].mean()))
                correct+=((z[mask]>0)==(yy[mask]>.5)).sum((0,1)).cpu().numpy()
                total+=int(mask.sum())*5
        return float(np.mean(losses)),(correct/total).tolist()
    log=[];best=1e6
    for step in range(1,STEPS+1):
        ids=rng.choice(train,128,replace=True,p=prob)
        xx,ss,mm,yy=batch(ids)
        error=loss(xx,ss,mm,yy)
        opt.zero_grad(set_to_none=True);error.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
        if step==STEPS//2:opt.param_groups[0]["lr"]=.00055
        if step in (1,300,900,1700,2600,3600,STEPS):
            cost,acc=score()
            log.append(dict(step=step,training_loss=float(error.detach()),validation_loss=cost,validation_accuracy=acc))
            if cost<best:
                best=cost
                torch.save(dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},step=step),HERE/"margin-head.pt")
            print("fit",step,round(cost,5),flush=True)
    rows=[r for group in manifest for r in group["maps"]]
    archive=HERE/"training-routes.json.gz"
    if not archive.exists():
        with archive.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0) as z:
            z.write(json.dumps(rows,separators=(",",":")).encode())
    put(HERE/"training-manifest.json",dict(shards=[{k:r[k] for k in ("file","sha256","states")} for r in manifest],
                  physical_routes_sha256=sha(archive)))
    put(HERE/"fit-report.json",dict(maps=len(rows),training_maps=3040,validation_maps=160,
            training_states=len(train),validation_states=len(val),validation_scored=len(sample),stats=diag,
            teacher_independent_checks=sum(r["crosschecks"] for r in rows),physical_route_count=2*len(rows),
            source_routes=dict(Counter(a["mode"] for row in rows for a in row["routes"])),
            selected_step=torch.load(HERE/"margin-head.pt",weights_only=True)["step"],weight_sha256=sha(HERE/"margin-head.pt"),
            log=log,seed=SEED,device=device))


if __name__=="__main__":
    main()
