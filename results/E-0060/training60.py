"""Matched imitation, calibration on public fit maps, and PPO from native rollouts."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from common60 import BlindView,MOVES,Policy,RUN,Status,cpu_state,episode,fit,gpu,make,model,panel,read,save,sha,stream


def delta(net,weights,before,after,base,grad):
    def winner(p):
        return torch.where(p.gather(1,base[:,None])[:,0]>=p.amax(1),base,p.argmax(1))
    return dict(weight=max(float((p.detach()-w).abs().max()) for p,w in zip(net.parameters(),weights)),
        probability=float((before-after).abs().max()),flips=int((winner(before)!=winner(after)).sum()),n=len(base),
        gradient=float(grad),peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated())


def check(d):
    if not (d["weight"]>0 and d["probability"]>0 and np.isfinite(d["gradient"]) and 0<d["gradient"] and
            d["peak_reserved"]<=.45*2**30):raise ValueError(d)


def imitate(tag,out,records):
    gpu();result={}
    for arm in ("focus","uniform"):
        parts=[]
        for folder,r in records:
            path=folder/r["name"]/(arm+".npz")
            assert sha(path)==r["examples"][arm]["sha256"]
            with np.load(path) as z:parts.append(tuple(z[k] for k in ("x","base","legal","target")))
        data=[np.concatenate(col) for col in zip(*parts)];positive=np.flatnonzero(data[-1].any(1))
        n=len(data[0]);assert n==5*len(records)
        net=model().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001)
        rng=np.random.default_rng(60003);start=1;end=1 if tag=="FF-IP" else 1600
        if tag=="FF-IT":
            src=RUN/"FF-IP";check(read(src/(arm+"-delta.json")))
            ck=torch.load(src/(arm+"-resume.pt"),weights_only=True)
            net.load_state_dict(ck["net"]);opt.load_state_dict(ck["opt"])
            rng.bit_generator.state=ck["rng"];start=ck["step"]+1
        log=[];sample_ids=[]
        for step in range(start,end+1):
            # Five slots per map make uniform over all slots exactly uniform over maps, then slots.
            idx=np.r_[rng.integers(n,size=64),rng.choice(positive,64) if len(positive) else rng.integers(n,size=64)]
            sample_ids.append(idx.astype(np.int32))
            x,b,m,target=[torch.as_tensor(a[idx],device="cuda") for a in data]
            need,q,alt,_=net.parts(x,b,m);pos=target.any(1)
            assert not (target&~alt).any()
            logq=q.masked_fill(~alt,-1e4).log_softmax(1)
            mass=logq.masked_fill(~target,-1e4).logsumexp(1)
            loss=F.binary_cross_entropy_with_logits(need,pos.float())-(mass*pos).sum()/pos.sum().clamp(min=1)
            if tag=="FF-IP":
                old=[v.detach().clone() for v in net.parameters()]
                with torch.no_grad():before=net(x,b,m).softmax(1)
            opt.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
            if not torch.isfinite(grad):raise ValueError("nonfinite supervised gradient")
            opt.step()
            if tag=="FF-IP":
                with torch.no_grad():after=net(x,b,m).softmax(1)
                d=delta(net,old,before,after,b,grad);save(out/(arm+"-delta.json"),d)
                np.savez_compressed(out/(arm+"-panel.npz"),idx=idx,before=before.cpu().numpy(),after=after.cpu().numpy())
                check(d)
            if step==start or step%100==0:log.append(dict(step=step,loss=float(loss.detach()),gradient=float(grad),positive=int(pos.sum())))
        save(out/(arm+"-loss.json"),log);np.savez_compressed(out/(arm+"-sampling.npz"),idx=np.stack(sample_ids))
        torch.save(cpu_state(net),out/(arm+".pt"))
        if tag=="FF-IP":torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,step=end),out/(arm+"-resume.pt"))
        result[arm]=dict(examples=n,positive=len(positive),updates=end,weights_sha=sha(out/(arm+".pt")),peak_reserved=torch.cuda.max_memory_reserved())
        assert result[arm]["peak_reserved"]<=.45*2**30
    return result


@torch.inference_mode()
def calibration_row(c):
    agents=[Policy(model(RUN/"FF-IT"/(arm+".pt"))) for arm in ("focus","uniform")]
    env=make(c);sequence=[];maxima=[None,None]
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);x,b,m=agents[0].inputs(v)
        if m.sum()>1:
            for i,agent in enumerate(agents):
                raw,_,_,_=agent.net.parts(*(torch.from_numpy(a) for a in (x,b,m)))
                score=float(raw);prev=maxima[i];maxima[i]=score if prev is None else max(prev,score)
        a=int(b);sequence.append(str(a));env.step(MOVES[a])
    return dict(name=c["name"],family=c["family"],status=env.status.name,success=env.status is Status.SUCCESS,
                moves="".join(sequence),focus=maxima[0],uniform=maxima[1])


def threshold(maxima,quota):
    seen=sorted((v for v in maxima if v is not None),reverse=True)
    return max(0.,seen[quota]) if len(seen)>quota else 0.


def calibrate(out,pool):
    assert threshold([.7,.7,.3]+[None]*47,1)==.7 and threshold([],0)==0.
    assert threshold([.5,.4]+[None]*48,1)==.4 and threshold([None]*100,2)==0.
    rr=stream(pool,calibration_row,fit(panel()["cal"]),out/"calibration.jsonl");result={}
    good=[r for r in rr if r["success"]];quota=int(.02*len(good))
    for arm in ("focus","uniform"):
        theta=threshold([r[arm] for r in good],quota)
        changed=[r["name"] for r in good if r[arm] is not None and r[arm]>theta]
        assert len(changed)<=quota
        net=model(RUN/"FF-IT"/(arm+".pt"));net.threshold.fill_(theta);torch.save(cpu_state(net),out/(arm+".pt"))
        result[arm]=dict(maps=len(rr),wins=len(good),quota=quota,changed=changed,threshold=theta,sha=sha(out/(arm+".pt")))
    return result


def rl(tag,out,pool):
    gpu();start=RUN/"FF-C/focus.pt";net=model(start).cuda();reference=model(start).cuda().eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0001);gen=torch.Generator().manual_seed(60004)
    rng=np.random.default_rng(60004);cases=fit(panel()["rl"]);packets=[]
    if tag=="FF-RT":
        check(read(RUN/"FF-RP/first-step.json"));ck=torch.load(RUN/"FF-RP/resume.pt",weights_only=True)
        net.load_state_dict(ck["net"]);opt.load_state_dict(ck["opt"]);gen.set_state(ck["gen"].cpu())
    for i in range(20):
        group=cases[i*10:(i+1)*10];seeds=rng.integers(2**32,size=10)
        if (tag=="FF-RP")!=(i==0):continue
        assert len({c["family"] for c in group})==10
        path=out/f"before-{i+1:02}.pt";torch.save(cpu_state(net),path)
        rr=list(pool.map(episode,[(c,str(path),int(seed)) for c,seed in zip(group,seeds)]))
        save(out/f"episodes-{i+1:02}.json",[r for r,_ in rr])
        x,b,m,a,old,r=[torch.from_numpy(np.concatenate(z)) for z in zip(*(s for _,s in rr))]
        lp0=old.gather(1,a[:,None])[:,0].clamp_min(torch.finfo(old.dtype).tiny).log()
        adv=(r-r.mean())/(r.std(unbiased=False)+1e-8)
        first=True
        for epoch in range(2):
            for ix in torch.randperm(len(a),generator=gen).split(128):
                xx,bb,mm,aa=x[ix].cuda(),b[ix].cuda(),m[ix].cuda(),a[ix].cuda()
                z=net(xx,bb,mm)/.7;logp=z.log_softmax(1)
                with torch.no_grad():ref=(reference(xx,bb,mm)/.7).log_softmax(1)
                ratio=(logp.gather(1,aa[:,None])[:,0]-lp0[ix].cuda()).exp();ad=adv[ix].cuda()
                loss=-torch.minimum(ratio*ad,ratio.clamp(.8,1.2)*ad).mean()+.05*(ref.exp()*(ref-logp)).sum(1).mean()
                if i==0 and first:
                    weights=[v.detach().clone() for v in net.parameters()];before=logp.detach().exp()
                    discrepancy=float((before-old[ix].cuda()).abs().max())
                    if discrepancy>1e-4:raise ValueError(("behavior probability mismatch",discrepancy))
                opt.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1)
                if not torch.isfinite(grad):raise ValueError("nonfinite PPO gradient")
                opt.step()
                if i==0 and first:
                    with torch.no_grad():after=(net(xx,bb,mm)/.7).softmax(1)
                    d=delta(net,weights,before,after,bb,grad);d["behavior_discrepancy"]=discrepancy
                    save(out/"first-step.json",d)
                    np.savez_compressed(out/"panel.npz",ix=ix.numpy(),actions=aa.cpu().numpy(),old=old[ix].numpy(),
                        before=before.cpu().numpy(),after=after.cpu().numpy(),adv=ad.cpu().numpy())
                    check(d)
                first=False
        assert torch.cuda.max_memory_reserved()<=.45*2**30
        packets.append(dict(packet=i+1,maps=10,steps=len(a),finishes=sum(r["success"] for r,_ in rr),
                            average_reward=np.mean([r["reward"] for r,_ in rr]),peak_reserved=torch.cuda.max_memory_reserved()))
        save(out/f"packet-{i+1:02}.json",packets[-1])
    if tag=="FF-RP":torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),gen=gen.get_state()),out/"resume.pt")
    torch.save(cpu_state(net),out/"frozen.pt")
    return dict(packets=packets,sha=sha(out/"frozen.pt"))
