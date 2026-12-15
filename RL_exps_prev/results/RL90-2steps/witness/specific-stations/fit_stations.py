"""Matched nearest-only and joint witness supervision with geometry-disjoint internal validation."""
from collections import Counter
import gzip
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import time
import numpy as np
import torch
from torch.nn import functional as F
import station_policy as pol
from station_banks import HERE,put,sha
from witness_data import SETS,SEED
STEPS=4800


def index(split):
    logs=[json.loads(f.read_bytes()) for f in sorted(SETS.glob(split+"-*.json"))]
    assert sum(len(v["maps"]) for v in logs)==(7000 if split=="fit" else 400)
    cache=HERE/"cache";cache.mkdir(exist_ok=True);tables={}
    sizes=sum(v["states"] for v in logs);off=0;role=np.zeros((sizes,8),bool)
    case_id=np.zeros(sizes,np.int32);cases=[]
    for entry in logs:
        file=SETS/entry["shard"];assert sha(file)==entry["sha256"]
        with np.load(file) as z:
            for key in z.files:
                a=z[key]
                if key not in tables:tables[key]=np.memmap(cache/(split+"-"+key+".bin"),mode="w+",dtype=a.dtype,shape=(sizes,*a.shape[1:]))
                tables[key][off:off+len(a)]=a
        for m in entry["maps"]:
            sl=slice(off,off+m["states"]);role[sl,m["compatible"]]=True;case_id[sl]=len(cases)
            off+=m["states"];cases.append(m)
    for a in tables.values():a.flush()
    assert role.any(1).all() and off==sizes
    tables["role"]=role
    # An ambiguous map receives one allowed set throughout its trajectory.
    return tables,cases,case_id,logs


def subset(data,ids,device):
    def arr(k,typ=None):
        v=np.asarray(data[k][ids]);return torch.from_numpy(v.astype(typ) if typ is not None else v).to(device)
    return (arr("im"),arr("sc",np.float32),arr("perm",np.int64),arr("x",np.float32),arr("m"),
            arr("role"),arr("d",np.int64),arr("near",np.int64),arr("common",np.float32))


def objective(model,batch,joint):
    im,sc,perm,x,m,allowed,d,near,physical=batch
    logits,gradient,common=model(im,sc,perm,x,m)
    near_loss=F.cross_entropy(common[:,:,:6].reshape(-1,8,2,3)[m].reshape(-1,3),near[m].reshape(-1))
    viability=F.binary_cross_entropy_with_logits(common[:,:,6:][m],physical[m])
    order=allowed.reshape(-1,2,4).any(2)
    order_log=logits.reshape(-1,2,4).logsumexp(2).log_softmax(1)
    order_loss=-torch.logsumexp(order_log.masked_fill(~order,-1e4),1).mean()
    loss=near_loss+.90*viability+.42*order_loss
    if joint:
        role_loss=-torch.logsumexp(logits.log_softmax(-1).masked_fill(~allowed,-1e4),dim=-1).mean()
        directions=F.cross_entropy(gradient[m].reshape(-1,3),d[m].reshape(-1))
        mass=logits.softmax(-1).reshape(-1,2,2,2)
        pair=allowed.reshape(-1,2,2,2)
        pf=mass.sum((1,3));pr=mass.sum((1,2))
        af=pair.any((1,3));ar=pair.any((1,2))
        post=gradient.softmax(-1)
        pred=torch.stack([(post[:,:,:2]*pf[:,None,:,None]).sum(2),(post[:,:,2:]*pr[:,None,:,None]).sum(2)],2)
        one=F.one_hot(d,3).bool()
        valid=torch.stack([(one[:,:,:2]&af[:,None,:,None]).any(2),(one[:,:,2:]&ar[:,None,:,None]).any(2)],2)
        witness=-torch.log((pred*valid).sum(-1).clamp_min(1e-7))[m].mean()
        loss=loss+.80*role_loss+.77*directions+.5*witness
    return loss


def train_family(family,fit,validation,weights,ids_valid):
    torch.manual_seed(SEED+12);rng=np.random.default_rng(SEED+12)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=pol.Stations().to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0013,weight_decay=.002)
    best=float("inf");log=[];joint=family=="specific";start=time.monotonic()
    for i in range(1,STEPS+1):
        ids=rng.choice(len(weights),96,p=weights)
        batch=subset(fit,ids,device)
        loss=objective(net,batch,joint);opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        if i==2500:opt.param_groups[0]["lr"]=.00052
        if i in (1,300,900,1700,2500,3400,4200,STEPS):
            scores=[]
            with torch.inference_mode():
                for j in range(0,len(ids_valid),96):scores.append(float(objective(net,subset(validation,ids_valid[j:j+96],device),joint)))
            val=float(np.mean(scores));log.append([i,float(loss.detach()),val])
            if val<best:
                torch.save(dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},step=i),HERE/(family+"-head.pt"));best=val
            print("network",family,i,round(val,4),round(time.monotonic()-start,1),flush=True)
    return dict(device=device,updates=STEPS,validation=log,selected_step=torch.load(HERE/(family+"-head.pt"),weights_only=True)["step"],sha256=sha(HERE/(family+"-head.pt")))


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    train,tc,tid,ts=index("fit");val,vc,vid,vs=index("validation")
    allowed=train["role"].reshape(-1,2,2,2)
    af=allowed.any((1,3));ar=allowed.any((1,2))
    d=train["d"];ne=train["near"];m=train["m"];physical=train["common"]
    dispute=((d[:,:,:2]!=ne[:,:,0,None])&af[:,None,:] | (d[:,:,2:]!=ne[:,:,1,None])&ar[:,None,:]).any(2)&m
    physical_choice=physical[:,:,1].max(1)!=physical[:,:,2].max(1)
    weights=1.+1.7*dispute.any(1)+1.1*physical_choice
    weights/=weights.sum()
    rng=np.random.default_rng(SEED+13);ii=rng.choice(len(val["m"]),min(2048,len(val["m"])),replace=False)
    result={}
    for family in ("specific","nearest"):
        receipt=HERE/(family+"-fit.json")
        if not receipt.exists():put(receipt,train_family(family,train,val,weights,ii))
        result[family]=json.loads(receipt.read_bytes())
    archive=HERE/"training-routes.json.gz"
    if not archive.exists():
        with archive.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0) as g:
            g.write(json.dumps({"fit":tc,"validation":vc},separators=(",",":")).encode())
    def counts(cases):return {str(k):v for k,v in Counter(len(m["compatible"]) for m in cases).items()}
    put(HERE/"training-report.json",dict(fit_maps=len(tc),validation_maps=len(vc),fit_states=len(train["m"]),validation_states=len(val["m"]),
            fit_pairs=counts(tc),validation_pairs=counts(vc),disputed_states=int(dispute.any(1).sum()),
            common_period_two_choice_states=int(physical_choice.sum()),families=result,
            training_routes_sha256=sha(archive),source_shards=[{k:z[k] for k in ("states","shard","sha256")} for z in ts+vs]))


if __name__=="__main__":main()
