"""Z01P/T. Layout convolution never receives an image of service readings."""
from collections import defaultdict
import argparse
import json

from common import MOVES,RUNS,append,initial,np,output,torch,write
from policy_impl import image


def transform(a,code):
    a=np.rot90(a,code%4,axes=(-2,-1))
    return np.flip(a,-1) if code>=4 else a


def bit_table():
    offsets=[a.value for a in MOVES];maps=np.zeros((8,256),np.uint8)
    for code in range(8):
        for value in range(256):
            for i,(dx,dy) in enumerate(offsets):
                if not value&(1<<i):continue
                for _ in range(code%4):dx,dy=dy,-dx
                if code>=4:dx=-dx
                maps[code,value]|=1<<offsets.index((dx,dy))
    return maps


REMAP=bit_table()


class Dataset:
    def __init__(self):
        folder=RUNS/"Z01d"
        if not (folder/"ready.json").is_file():raise ValueError("missing Z01d")
        split=json.loads((folder/"split.json").read_bytes());held=set(split["held"])
        self.samples=[];self.fit=[];self.held=[]
        for i,name in enumerate(split["cases"]):
            with np.load(folder/f"case-{i:04}.npz") as f:sample={k:f[k] for k in f}
            self.samples.append(sample)
            group=self.held if name in held else self.fit
            group.extend((i,j) for j in range(len(sample["boards"])))

    def make_batch(self,pairs,rng,augment):
        pictures=[];indices=[];locations=[];sensors=[];bits=[];legals=[];meta=[]
        for b,(i,j) in enumerate(pairs):
            sample=self.samples[i]
            code=int(rng.integers(8)) if augment else 0
            board=transform(sample["boards"][j],code)
            mask=transform(sample["mask"][j],code)
            labels=transform(sample["labels"],code)
            legal=transform(sample["legal"],code)
            readings=transform(sample["readings"],code)
            pictures.append(image(board))
            real=np.zeros(sample["legal"].shape,bool)
            rx,ry=sample["real"][j];real[ry,rx]=True
            real=transform(real,code)
            ys,xs=np.where(mask)
            remaining=np.flatnonzero(~real[ys,xs]) if not augment else np.arange(len(ys))
            n=min(len(remaining),48)
            ids=rng.choice(remaining,size=n,replace=False)
            xy=[(int(xs[t]),int(ys[t])) for t in ids]
            if not augment:
                ry,rx=np.argwhere(real)[0];xy.append((int(rx),int(ry)))
            coverage=float((board!=1).mean())
            for x,y in xy:
                locations.append((x,y));indices.append(b)
                sensors.append(readings[:,y,x]);bits.append(REMAP[code,labels[:,y,x]])
                legals.append(REMAP[code,legal[y,x]])
                meta.append((i,j,int(real[y,x]),int(coverage>=.1)+int(coverage>=.3)))
        height=max(p.shape[1] for p in pictures);width=max(p.shape[2] for p in pictures)
        pixels=np.zeros((len(pictures),13,height,width),np.float32)
        for i,arr in enumerate(pictures):pixels[i,:,:arr.shape[1],:arr.shape[2]]=arr
        dev=lambda a:torch.as_tensor(np.asarray(a),device="cuda")
        return (dev(pixels),dev(indices).long(),dev(locations).long(),dev(sensors).float(),
                dev(bits).long(),dev(legals).long(),np.asarray(meta))


def measure(raw,bits,legal):
    flags=1<<torch.arange(8,device=raw.device)
    allowed=(legal[:,None]&flags)!=0
    correct=(bits[:,:,None]&flags)!=0
    present=bits>0
    constrained=raw.masked_fill(~allowed[:,None,:],-1e4)
    optimal=constrained.masked_fill(~correct,-1e4)
    losses=(constrained.logsumexp(-1)-optimal.logsumexp(-1)).masked_fill(~present,0)
    good=correct.gather(-1,constrained.argmax(-1,keepdim=True)).squeeze(-1) & present
    denom=present.sum(0)
    loss=((losses.sum(0)/denom.clamp_min(1))*(denom>0)).sum()/(denom>0).sum().clamp_min(1)
    return loss,losses,good,present,allowed.sum(-1)>=2


def forward(layout,data):
    pix,idx,xy,reads,_,_,_=data
    spatial,pooled=layout.embed(pix)
    return layout.read(spatial,pooled,idx,xy,reads)


@torch.no_grad()
def isolated_read(layout,data):
    pix,idx,xy,reads,_,_,_=data
    spatial,pooled=layout.embed(pix)
    raw=layout.read(spatial,pooled,idx,xy,reads)
    changed=reads.clone();changed[1:]=torch.flip(changed[1:],[0])+37
    same=layout.read(spatial,pooled,idx,xy,changed)
    isolated=layout.read(spatial,pooled,idx[:1],xy[:1],reads[:1])
    own=reads[:1]+37
    positive=layout.read(spatial,pooled,idx[:1],xy[:1],own)
    return dict(other_readings=float((raw[0]-same[0]).abs().max()),
        single_query=float((raw[:1]-isolated).abs().max()),
        own_readings=float((isolated-positive).abs().max()))


@torch.no_grad()
def validate(net,dataset):
    rng=np.random.default_rng(32005)
    # A geometry contributes one mean to each reported subset.
    counts=defaultdict(lambda:np.zeros((2,4,3),np.float64))
    for start in range(0,len(dataset.held),12):
        data=dataset.make_batch(dataset.held[start:start+12],rng,False)
        _,loss,good,present,ambiguous=measure(forward(net.layout,data),data[4],data[5])
        ok=(present & ambiguous[:,None]).sum(-1).cpu().numpy()
        correct=(good & ambiguous[:,None]).sum(-1).cpu().numpy()
        loss=(loss*ambiguous[:,None]).sum(-1).cpu().numpy()
        for (i,j,actual,bucket),n,c,l in zip(data[-1],ok,correct,loss):
            if n:
                counts[i][actual,bucket]+=(n,c,l)
                counts[i][actual,3]+=(n,c,l)
    results={}
    for actual,name in ((0,"virtual"),(1,"real")):
        results[name]={}
        for b,key in enumerate(("under_10","10_to_30","over_30","all")):
            sums=np.stack([m[actual,b] for m in counts.values()])
            rows=sums[sums[:,0]>0]
            if len(rows):
                results[name][key]=dict(maps=len(rows),queries=int(rows[:,0].sum()),
                    accuracy=float((rows[:,1]/rows[:,0]).mean()),loss=float((rows[:,2]/rows[:,0]).mean()))
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",choices=("Z01P","Z01T"))
    tag=parser.parse_args().run
    out=output(tag);data=Dataset();net=initial().cuda();net.base.requires_grad_(False)
    opt=torch.optim.AdamW(net.layout.parameters(),lr=.001)
    rng=np.random.default_rng(32002);begin,end=1,1
    if tag=="Z01T":
        chk=torch.load(RUNS/"Z01P/resume.pt",map_location="cuda",weights_only=True)
        net.load_state_dict(chk["net"]);opt.load_state_dict(chk["opt"]);rng.bit_generator.state=chk["rng"]
        begin,end=2,3000
    best=None
    for u in range(begin,end+1):
        chosen=[data.fit[i] for i in rng.integers(len(data.fit),size=12)]
        batch=data.make_batch(chosen,rng,True)
        logits=forward(net.layout,batch)
        loss=measure(logits,batch[4],batch[5])[0]
        if u==1:
            write(out/"initial-calibration.json",validate(net,data))
            raw=isolated_read(net.layout,batch)
            if raw["other_readings"]>1e-6 or raw["single_query"]>1e-6 or raw["own_readings"]==0:
                write(out/"boundary.json",raw);raise ValueError("query isolation control failed")
            before=net.layout.direction[-1].weight.detach().clone()
            prob=logits.detach().softmax(-1)
            write(out/"boundary.json",raw)
        opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.layout.parameters(),2.);opt.step()
        if u==1:
            with torch.no_grad():
                dp=float((forward(net.layout,batch).softmax(-1)-prob).abs().max())
                dw=float((net.layout.direction[-1].weight-before).abs().max())
            write(out/"gpu.json",dict(weights=dw,probabilities=dp,loss=float(loss.detach()),norm=float(norm),
                device="cuda",gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_reserved()))
            if dp<=0 or dw<=0:raise ValueError("supervised pilot did not update")
            values=validate(net,data)
            write(out/"first-calibration.json",values)
        if u==1 or u%50==0:
            append(out/"loss.jsonl",dict(update=u,loss=float(loss.detach()),norm=float(norm)))
        if u in (500,1500,3000):
            values=validate(net,data);append(out/"calibration.jsonl",dict(update=u,**values))
            score=(values["virtual"]["all"]["accuracy"],-values["virtual"]["all"]["loss"])
            path=out/f"update-{u:04}.pt";torch.save(net.state_dict(),path)
            if best is None or score>best:
                best=score;(out/"frozen.pt").write_bytes(path.read_bytes())
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"resume.pt")


if __name__=="__main__":
    main()
