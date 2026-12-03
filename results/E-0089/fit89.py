import argparse
from collections import Counter
import json
import numpy as np
import torch
from common89 import RUN, append, output, read, save, sha
from roads89 import Costs


def indexes():
    folders=[RUN/"LR01p",*sorted(RUN.glob("LR01t-*"))]
    if len(folders)!=11:
        raise ValueError("all ten registered family collections are required")
    records=[]
    for folder in folders:
        index=folder/"index.jsonl"
        result=json.loads((folder/"result.json").read_bytes())
        if sha(index)!=result["index"]:
            raise ValueError(f"changed collection {folder.name}")
        items=read(index)
        if len(items)!=result["maps"]:
            raise ValueError("incomplete collection")
        records.extend((folder,item) for item in items)
    if len({r["i"] for _,r in records})!=1260:
        raise ValueError("overlapping or missing maps")
    return sorted(records,key=lambda item:item[1]["i"])


class Panel:
    def __init__(self,role,arm):
        data,prices=[],[]
        self.maps=[]
        self.frame_sets=[]
        self.counts=Counter()
        start=0
        for folder,item in indexes():
            if item["role"]!=role:
                continue
            path=folder/item["data"]
            if sha(path)!=item["sha"]:
                raise ValueError(f"changed example {path.name}")
            with np.load(path) as a:
                x=a[arm+"_x"]
                p=a[arm+"_price"]
                slot=a[arm+"_slot"]
                other=a[("W" if arm=="L" else "L")+"_price"]
                if not (other>=0).any() or not (p>=0).any():
                    self.counts["excluded_maps"]+=1
                    continue
            usable=(p>=0).any(1)
            frames=[np.flatnonzero((slot==j)&usable)+start for j in range(4)]
            self.counts["excluded_frames"]+=sum(len(f)==0 for f in frames)
            self.counts["excluded_sites"]+=int((~usable).sum())
            self.counts["all_sites"]+=len(usable)
            self.maps.append((item["name"],item["family"]))
            self.frame_sets.append([ids for ids in frames if len(ids)])
            data.append(x)
            prices.append(p)
            start+=len(p)
        self.x=np.concatenate(data)
        self.price=np.concatenate(prices)
        self.actions=[np.flatnonzero(row>=0) for row in self.price]

    def sample(self,seeds):
        size=len(seeds[0])
        ids=np.empty(size,int)
        moves=np.empty(size,int)
        for k in range(size):
            geo=int(seeds[0][k]*len(self.maps))
            frames=self.frame_sets[geo]
            frame=frames[int(seeds[1][k]*len(frames))]
            site=frame[int(seeds[2][k]*len(frame))]
            actions=self.actions[site]
            ids[k]=site
            moves[k]=actions[int(seeds[3][k]*len(actions))]
        return torch.as_tensor(self.x[ids,moves],device="cuda"),torch.as_tensor(
            self.price[ids,moves],device="cuda",dtype=torch.float32)

    def predict(self,model):
        flat=torch.from_numpy(self.x.reshape(-1,self.x.shape[-1]))
        device=next(model.parameters()).device
        with torch.no_grad():
            return torch.cat([model(x.to(device)).cpu() for x in flat.split(8192)]).numpy().reshape(-1,8)

    def map_means(self,values):
        return np.asarray([np.mean([values[ids].mean(0) for ids in frames],axis=0) for frames in self.frame_sets])

    def mse(self,model):
        mask=self.price>=0
        loss=(np.square(self.predict(model)-self.price)*mask).sum(1)/mask.sum(1).clip(1)
        return float(self.map_means(loss).mean())


def init_costs():
    torch.manual_seed(89003)
    return Costs().cuda()


def fit(tag,arm,out):
    pilot=tag=="LR02p"
    train=Panel("fit",arm)
    model=init_costs()
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    rng=np.random.default_rng(89004)
    tunes=[] if pilot else [Panel("tune",k) for k in ("W","L")]
    best=None
    save(out/"panel.json",dict(maps=train.maps,counts=train.counts))
    for u in range(1,2 if pilot else 2001):
        x,y=train.sample(rng.random((4,128)))
        old=[p.detach().clone() for p in model.parameters()]
        opt.zero_grad()
        pred=model(x)
        loss=(pred-y).square().mean()
        loss.backward()
        grad=float(sum(p.grad.square().sum() for p in model.parameters()).sqrt())
        opt.step()
        with torch.no_grad():
            dc=float((model(x)-pred).abs().max())
            dw=max(float((p-v).abs().max()) for p,v in zip(model.parameters(),old))
        peak=torch.cuda.max_memory_reserved()
        if peak>.30*1024**3 or not np.isfinite(grad+dc):
            raise ValueError("invalid cost update")
        append(out/"updates.jsonl",dict(update=u,loss=float(loss.detach()),grad=grad,weights=dw,
                                       cost=dc,peak=peak,device=torch.cuda.get_device_name()))
        if pilot:
            if min(grad,dc,dw)<=0:
                raise ValueError("no update in preparation pilot")
            save(out/"result.json",dict(grad=grad,weights=dw,cost=dc,peak=peak))
        if u in (500,1000,2000):
            errors=[panel.mse(model) for panel in tunes]
            score=float(np.mean(errors))
            path=out/f"route-{u:04}.pt"
            torch.save(model.state_dict(),path)
            append(out/"tune.jsonl",dict(update=u,mse=score,by_arm=errors,sha=sha(path)))
            if best is None or score<best:
                best=score
                (out/"selected.pt").write_bytes(path.read_bytes())
                save(out/"selection.json",dict(update=u,mse=score,sha=sha(path)))


def held(out):
    per_panel={}
    for arm in ("W","L"):
        panel=Panel("held",arm)
        pub=panel.x[:,:,44].argmax(1)
        legal=panel.x[:,:,47]>0
        ids=np.arange(len(pub))
        right=panel.price[ids,pub]==0
        preds={"public":pub}
        for trained in ("W","L"):
            model=init_costs()
            path=RUN/f"LR02t-{trained}/selected.pt"
            if sha(path)!=json.loads((path.parent/"selection.json").read_bytes())["sha"]:
                raise ValueError("held weights changed")
            model.load_state_dict(torch.load(path,weights_only=True))
            costs=np.where(legal,panel.predict(model),np.inf)
            best=costs.argmin(1)
            preds[trained]=np.where(costs[ids,pub]-costs[ids,best]>.6,best,pub)
        rows=[]
        for name,p in preds.items():
            good=panel.price[ids,p]==0
            metrics=np.stack((good,good&~right,~good&right,p!=pub,right),-1)
            rows.append(panel.map_means(metrics))
        measured=np.stack(rows,axis=1)
        for (n,f),score in zip(panel.maps,measured):
            append(out/"maps.jsonl",dict(panel=arm,name=n,family=f,values=score.tolist()))
        pools={}
        for i,(_,f) in enumerate(panel.maps):
            pools.setdefault(f,[]).append(i)
        delta=measured[:,2,0]-measured[:,1,0]
        rng=np.random.default_rng(89005)
        boot=np.concatenate([rng.choice(v,size=(2000,len(v))) for v in pools.values()],axis=1)
        per_panel[arm]=dict(maps=len(panel.maps),counts=panel.counts,columns=list(preds),
                            metrics=["accuracy","corrected","lost","changed","public-right"],
                            means=measured.mean(0).tolist(),L_minus_W=float(delta.mean()),
                            CI95=np.quantile(delta[boot].mean(1),[.025,.975]).tolist(),
                            families={f:measured[ix].mean(0).tolist() for f,ix in pools.items()})
    save(out/"result.json",per_panel)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("LR02p","LR02t","LR03"))
    parser.add_argument("--arm",choices=("W","L"))
    args=parser.parse_args()
    if bool(args.arm)!=(args.tag!="LR03"):
        parser.error("specify an arm for preparation only")
    torch.set_num_threads(1)
    out=output(args.tag+("-"+args.arm if args.arm else ""))
    try:
        if args.arm:
            fit(args.tag,args.arm,out)
        else:
            held(out)
    except Exception as exc:
        save(out/"failure.json",dict(error=repr(exc)))
        raise
