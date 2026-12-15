"""Matched terminal-price regression and end-to-end supervision of the Bellman choice."""
from functools import lru_cache
import torch.nn.functional as F
from common import *

class Dataset:
    def __init__(self):
        folder=RUN/"P01";self.info=read(folder/"index.json")
        self.fit=[];self.hold=[]
        for r in self.info:
            (self.hold if r["held"] else self.fit).extend((r["i"],j) for j in range(r["n"]))
        self.verified=set()
        self.load=lru_cache(maxsize=32)(self._load)

    def _load(self,i):
        path=RUN/"P01"/f"panel-{i:04}.npz"
        if i not in self.verified:
            if sha(path)!=self.info[i]["sha"]:raise ValueError(path)
            self.verified.add(i)
        with np.load(path) as z:
            return [tuple(z[f"{j}{n}"] for n in "pdtmyxr") for j in range(self.info[i]["n"])]

    def batch(self,pairs):return pack([self.load(i)[j] for i,j in pairs])

def loss(net,batch,direct):
    pair,pre,tie,mask,bits,truth,actual=batch
    if not direct:
        pred=net.cost(pair);use=truth>=0
        return F.smooth_l1_loss(pred[use].log1p(),truth[use].log1p(),beta=.10)
    logits,_=net(pair,pre,tie,mask,softgrad=True)
    correct=(bits[...,None]&(1<<torch.arange(8,device="cuda")))!=0
    use=(bits>0)&(mask.sum(-1)>=2)
    if not use.any():return net.cost(pair).sum()*0
    good=logits.masked_fill(~correct,-1e5)
    return (logits.logsumexp(-1)-good.logsumexp(-1))[use].mean()

@torch.no_grad()
def measure(net,data):
    by={};total_abs=total_pairs=0
    for start in range(0,len(data.hold),24):
        ids=data.hold[start:start+24];batch=data.batch(ids);p,d,t,m,b,y,actual=batch
        z,_=net(p,d,t,m);a=z.argmax(-1)
        good=((b.long()>>a)&1).bool()
        valid=(m.sum(-1)>=2)&(b>0)
        err=(net.cost(p)-y).abs()
        use=y>=0;total_abs+=float(err[use].sum());total_pairs+=int(use.sum())
        for j,(i,_) in enumerate(ids):
            row=by.setdefault(i,dict(real=[0,0],virtual=[0,0]))
            for name,subset in (("real",actual[j]),("virtual",~actual[j])):
                keep=valid[j]&subset
                row[name][0]+=int((good[j]&keep).sum());row[name][1]+=int(keep.sum())
    score={}
    for name in ("real","virtual"):
        obs=[r[name] for r in by.values() if r[name][1]]
        score[name]=dict(maps=len(obs),correct=sum(v[0] for v in obs),n=sum(v[1] for v in obs),
             macro=float(np.mean([a/b for a,b in obs])))
    return dict(accuracy=score,mae=total_abs/total_pairs,pairs=total_pairs,by_map=by)

def run(stage,out):
    gpu();data=Dataset();direct=stage=="P03D";matched=stage in ("P03D","P03R")
    net=init(RUN/"P02R/frozen.pt" if matched else None).cuda()
    net.tie.requires_grad_(False)
    opt=torch.optim.AdamW(net.price.parameters(),lr=.0005 if matched else .001)
    rng=np.random.default_rng(35003 if matched else 35002)
    start=0
    if stage=="P02R":
        state=torch.load(RUN/"P02P/state.pt",weights_only=False)
        net.load_state_dict(state["net"]);opt.load_state_dict(state["opt"])
        rng.bit_generator.state=state["rng"];start=1
    log=[]
    for step in range(start,1 if stage=="P02P" else 600):
        # Four independently sampled maps, six target panels from each. Same seed and stream in both arms.
        maps=np.array([r["i"] for r in data.info if not r["held"]])
        chosen=rng.choice(maps,4,replace=False)
        ids=[(int(i),int(j)) for i in chosen for j in rng.choice(data.info[i]["n"],6,replace=data.info[i]["n"]<6)]
        batch=data.batch(ids)
        if stage=="P02P":
            pars=[v.detach().clone() for v in net.parameters()]
            with torch.no_grad():
                old,h=net(*batch[:4]);straight,soft_h=net(*batch[:4],softgrad=True)
                err=float((h-soft_h).abs().max());assert err<1e-5
                assert torch.equal(old,straight)
                old=old.softmax(-1)
        value=loss(net,batch,direct)
        opt.zero_grad();value.backward();torch.nn.utils.clip_grad_norm_(net.price.parameters(),2);opt.step()
        if step%50==0 or step==599:
            log.append(dict(step=step+1,loss=float(value.detach())))
        if stage=="P02P":
            with torch.no_grad():new=net(*batch[:4])[0].softmax(-1)
            evidence=pilot(net,old,new,pars);evidence.update(forward_error=err,panels=len(ids))
            save(out/"delta.json",evidence)
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"state.pt")
            assert evidence["weight"]>0 and evidence["probability"]>0 and evidence["peak_reserved"]<=.45*2**30
            print(evidence,flush=True);return
    save(out/"fit.json",log);torch.save({k:v.cpu() for k,v in net.state_dict().items()},out/"frozen.pt")
    scores=measure(net,data);save(out/"held.json",scores)
    print(stage,scores["accuracy"],scores["mae"],flush=True)
