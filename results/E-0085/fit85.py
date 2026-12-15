import argparse
from pathlib import Path
import torch.nn.functional as F
from addressed85 import Sequence
from common85 import RUN, append, np, output, read, save, sha, torch


class Dataset:
    def __init__(self,roles):
        stored={k:[] for k in ("local","overview","scalar","legal","target","moves","mask","distance")}
        map_ranges=[]
        query_ranges=[]
        n_obs,n_q=0,0
        self.names=[]
        self.sources=[]
        for stage in ("AP01p","AP01t"):
            directory=RUN/stage
            import json
            seal=json.loads((directory/"result.json").read_bytes())
            if sha(directory/"index.jsonl")!=seal["index"]:
                raise ValueError(f"{stage} index changed")
            for entry in read(directory/"index.jsonl"):
                if entry["role"] not in roles:
                    continue
                path=directory/entry["file"]
                if sha(path)!=entry["sha"]:
                    raise ValueError(path)
                with np.load(path) as a:
                    n=len(a["local"])
                    slot=a["slot"]
                    counts=np.bincount(slot,minlength=n)
                    if np.any(counts<=0) or not np.array_equal(slot,np.repeat(np.arange(n),counts)):
                        raise ValueError(f"unindexed target: {path}")
                    offsets=n_q+np.concatenate(([0],counts.cumsum()))
                    for l,u in zip(offsets[:-1],offsets[1:]):
                        query_ranges.append((l,u))
                    map_ranges.append((n_obs,n_obs+n))
                    self.names.append(entry["name"])
                    self.sources.append((entry["i"],a["sample_positions"].tolist()))
                    for key in stored:
                        stored[key].append(a[key])
                    n_q+=len(slot)
                    n_obs+=n
        self.arrays={k:np.concatenate(v) for k,v in stored.items()}
        self.map_ranges=np.asarray(map_ranges)
        self.query_ranges=np.asarray(query_ranges)
        self.query_to_obs=np.repeat(np.arange(n_obs),np.diff(self.query_ranges).ravel())
        self.obs_to_map=np.repeat(np.arange(len(map_ranges)),np.diff(self.map_ranges).ravel())

    def sample(self,rng,n):
        m=rng.integers(len(self.names),size=n)
        l,u=self.map_ranges[m].T
        obs=rng.integers(l,u)
        l,u=self.query_ranges[obs].T
        return rng.integers(l,u)

    def batch(self,ids):
        obs=self.query_to_obs[ids]
        a=self.arrays
        return tuple(torch.as_tensor(a[k][at],device="cuda")
                     for k,at in (("local",obs),("overview",obs),("scalar",obs),("target",ids),
                                  ("legal",obs),("moves",ids)))


def objective(model,batch):
    local,world,scalar,target,legal,moves=batch
    mix,seq=model(local,world,scalar,target)
    m=moves.long()
    choose=m.clamp_min(0)[:,None,:,None].expand(-1,4,-1,1)
    logs=F.log_softmax(seq,-1).gather(-1,choose).squeeze(-1)
    component=(logs*(m>=0)[:,None]).sum(-1)
    nll=-torch.logsumexp(F.log_softmax(mix,-1)+component,1)/(m>=0).sum(-1)
    first=(mix.softmax(-1)[:,:,None]*seq[:,:,0].softmax(-1)).sum(1)*legal
    return nll,first/first.sum(-1,keepdim=True).clamp_min(1e-20)


@torch.no_grad()
def measure(model,dataset):
    total=np.zeros(len(dataset.names))
    count=np.zeros(len(total))
    size=len(dataset.query_to_obs)
    for ids in np.array_split(np.arange(size),max(1,(size+255)//256)):
        loss,_=objective(model,dataset.batch(ids))
        groups=dataset.obs_to_map[dataset.query_to_obs[ids]]
        np.add.at(total,groups,loss.cpu().numpy())
        np.add.at(count,groups,1)
    return (total/count).mean().item()


def train(tag,out):
    pilot=tag=="AP02p"
    torch.manual_seed(85002)
    torch.set_num_threads(1)
    model=Sequence().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    rng=np.random.default_rng(85003)
    start=1
    if not pilot:
        state=torch.load(RUN/"AP02p/resume.pt",map_location="cuda",weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.bit_generator.state=state["rng"]
        start=2
    fit=Dataset({"fit"})
    assert len(fit.names)==4000
    tune=None if pilot else Dataset({"tune"})
    best=(np.inf,0)
    for update in range(start,2 if pilot else 3601):
        batch=fit.batch(fit.sample(rng,128))
        opt.zero_grad()
        losses,first=objective(model,batch)
        loss=losses.mean()
        if pilot:
            prev=[p.detach().clone() for p in model.parameters()]
            old=first.detach().clone()
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2))
        opt.step()
        if not np.isfinite(grad) or not torch.isfinite(loss):
            raise ValueError("nonfinite outcome")
        if pilot:
            with torch.no_grad():
                dp=float((objective(model,batch)[1]-old).abs().max())
                ds=max(float((p-q).abs().max()) for p,q in zip(model.parameters(),prev))
            peak=torch.cuda.max_memory_reserved()
            save(out/"result.json",dict(grad=grad,weights=ds,physical=dp,peak=peak,
                                        gpu=torch.cuda.get_device_name(),loss=float(loss.detach())))
            if min(dp,ds,grad)<=0 or peak>.65*1024**3:
                raise ValueError("pilot outside admission")
            torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"resume.pt")
        if update%100==0 or pilot:
            append(out/"updates.jsonl",dict(update=update,loss=float(loss.detach()),grad=grad,
                                           peak=torch.cuda.max_memory_reserved()))
        if update%1200==0:
            nll=measure(model,tune)
            path=out/f"route-{update}.pt"
            torch.save(model.state_dict(),path)
            append(out/"tune.jsonl",dict(update=update,nll=nll,sha=sha(path)))
            if (nll,update)<best:
                best=(nll,update)
                (out/"selected.pt").write_bytes(path.read_bytes())
                save(out/"selected.json",dict(update=update,nll=nll,sha=sha(path)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("AP02p","AP02t"))
    tag=parser.parse_args().tag
    out=output(tag)
    try:
        train(tag,out)
    except Exception as error:
        save(out/"failure.json",dict(reason=repr(error)))
        raise
