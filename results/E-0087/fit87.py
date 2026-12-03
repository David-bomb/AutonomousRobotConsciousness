"""Equal map batches and compute for both supervised arms."""
import sys,time
from collections import Counter
import numpy as np
import torch
from common87 import RUN,read,rows,sha,write,append,output
from data87 import prepare_set,load_map
from policy_impl import FieldNet,pad


def initial():
    torch.manual_seed(87002)
    return FieldNet()


def schedule(index,updates,seed):
    rng=np.random.default_rng(seed)
    return [[(index[i]["name"],int(rng.integers(index[i]["frames"]))) for i in rng.choice(len(index),8,replace=False)]
            for _ in range(updates)]


def update(net,opt,source,batch,dense):
    items=[(load_map(source,n),i) for n,i in batch]
    def field(key):
        return pad([a[key][i] for a,i in items],"cuda")
    x=field("input")
    legal=torch.as_tensor(np.stack([a["legal"][i] for a,i in items]),device="cuda")
    valid=pad([np.ones(a["truth"][i].shape,bool) for a,i in items],"cuda")
    bit=field("truth").long()
    sites=field("group")>0
    hit=((bit[:,None]>>torch.arange(8,device="cuda")[None,:,None,None])&1).float()
    target=hit/hit.sum(1,keepdim=True).clamp_min(1)
    logits=net(x,valid,legal)
    ce=-(target*logits.log_softmax(1)).sum(1)
    groups=torch.stack([(bit>0)&sites,(bit>0)&~sites],1)
    num=groups.sum((2,3))
    losses=(ce[:,None]*groups).sum((2,3))/num.clamp_min(1)
    selected=torch.tensor([1.,float(dense)],device="cuda")[None]*(num>0)
    loss=((losses*selected).sum(1)/selected.sum(1).clamp_min(1)).mean()
    opt.zero_grad()
    loss.backward()
    grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.))
    opt.step()
    return float(loss.detach()),grad,num.detach().cpu().tolist()


def fit(tag):
    out=output(tag)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    pilot=tag=="F87-P"
    split=read(RUN/"F87-LOCK/split.json")
    source=out if pilot else RUN/"F87-D"
    if pilot:
        preptime=prepare_set(out,split["pilot"])
        maps,updates=20,32
    else:
        p=read(RUN/"F87-P/result.json")
        maps,updates=p["maps"],p["updates"]
    index=rows(source/"maps.jsonl")[:maps]
    batches=schedule(index,updates,87005 if pilot else 87004)
    write(out/"batches.json",batches)
    net=initial()
    torch.save(net.state_dict(),out/"initial.pt")
    if not pilot:
        net.load_state_dict(torch.load(RUN/"F87-P/initial.pt",map_location="cpu",weights_only=True))
    net.cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    first=net.output.weight.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    for i,batch in enumerate(batches):
        loss,norm,nums=update(net,opt,source,batch,tag!="F87-A")
        append(out/"updates.jsonl",dict(update=i+1,loss=loss,grad=norm,denominators=nums))
        peak=torch.cuda.max_memory_reserved()
        if peak>384*1024**2:
            raise RuntimeError(f"GPU reserve exceeded: {peak}")
    torch.cuda.synchronize()
    secs=time.monotonic()-start
    delta=float((net.output.weight.detach()-first).abs().max())
    assert delta>0 and norm>0
    torch.save(net.cpu().state_dict(),out/"final.pt")
    res=dict(completed=updates,fit_maps=maps,seconds=secs,peak=peak,delta=delta,
             batches=sha(out/"batches.json"),weights=sha(out/"final.pt"))
    if pilot:
        large=secs<90 and preptime<60
        res.update(prep_seconds=preptime,maps=1000 if large else 400,updates=1400 if large else 560)
    write(out/"result.json",res)


if __name__=="__main__":
    if sys.argv[1] not in ("F87-P","F87-A","F87-B"):
        raise ValueError(sys.argv[1])
    fit(sys.argv[1])
