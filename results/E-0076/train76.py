"""Matched fitting of action labels and on-policy native PPO."""
import numpy as np
import torch
from common76 import RUN,cpu_state,episode,fit,gpu,model,panel,read,save,sha


def delta(net,weights,before,after,grad):
    return dict(weight=max(float((p.detach()-w).abs().max()) for p,w in zip(net.parameters(),weights)),
        probability=float((before-after).abs().max()),flips=int((before.argmax(1)!=after.argmax(1)).sum()),n=len(before),
        gradient=float(grad),peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated())


def check(d):
    if not (d["weight"]>0 and d["probability"]>0 and np.isfinite(d["gradient"]) and 0<d["gradient"] and
            d["peak_reserved"]<=.45*2**30):raise ValueError(d)


def imitate(tag,out,records):
    gpu();result={}
    for arm in ("replay","graph"):
        parts=[]
        for folder,r in records:
            path=folder/(r["name"]+".npz");assert sha(path)==r["sha"]
            with np.load(path) as z:
                valid=z[arm][:,0,58]>0
                parts.append(tuple(z[k][valid] for k in (arm,"prior","legal","target")))
        data=[np.concatenate(col) for col in zip(*parts)];n=len(data[0]);assert n
        net=model(arm=arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0007)
        rng=np.random.default_rng(76003);start=1;end=1 if tag=="P-IP" else 800
        if tag=="P-IT":
            src=RUN/"P-IP";check(read(src/(arm+"-delta.json")));ck=torch.load(src/(arm+"-resume.pt"),weights_only=True)
            net.load_state_dict(ck["net"]);opt.load_state_dict(ck["opt"]);rng.bit_generator.state=ck["rng"];start=2
        log=[];sample_ids=[]
        for step in range(start,end+1):
            idx=rng.integers(n,size=128);sample_ids.append(idx.astype(np.int32))
            x,b,m,target=[torch.as_tensor(a[idx],device="cuda") for a in data]
            z=net(x,b,m);lp=z.log_softmax(1);ref=b.log_softmax(1)
            loss=-lp.masked_fill(~target,-1e4).logsumexp(1).mean()+.2*(ref.exp()*(ref-lp)).sum(1).mean()
            if tag=="P-IP":
                old=[v.detach().clone() for v in net.parameters()];before=z.detach().softmax(1)
            opt.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
            if not torch.isfinite(grad):raise ValueError("nonfinite supervised gradient")
            opt.step()
            if tag=="P-IP":
                with torch.no_grad():after=net(x,b,m).softmax(1)
                d=delta(net,old,before,after,grad);save(out/(arm+"-delta.json"),d)
                np.savez_compressed(out/(arm+"-panel.npz"),idx=idx,before=before.cpu().numpy(),after=after.cpu().numpy());check(d)
            if step==start or step%100==0:log.append(dict(step=step,loss=float(loss.detach()),gradient=float(grad)))
        save(out/(arm+"-loss.json"),log);np.savez_compressed(out/(arm+"-sampling.npz"),idx=np.stack(sample_ids))
        torch.save(cpu_state(net),out/(arm+".pt"))
        if tag=="P-IP":torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/(arm+"-resume.pt"))
        result[arm]=dict(accepted=n,updates=end,weights_sha=sha(out/(arm+".pt")),peak_reserved=torch.cuda.max_memory_reserved())
        assert result[arm]["peak_reserved"]<=.45*2**30
    return result


def rl(tag,out,pool):
    gpu();start=RUN/"P-IT/replay.pt";net=model(start).cuda();reference=model(start).cuda().eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0001);gen=torch.Generator().manual_seed(76004)
    rng=np.random.default_rng(76004);cases=fit(panel()["rl"]);packets=[]
    if tag=="P-RT":
        check(read(RUN/"P-RP/first-step.json"));ck=torch.load(RUN/"P-RP/resume.pt",weights_only=True)
        net.load_state_dict(ck["net"]);opt.load_state_dict(ck["opt"]);gen.set_state(ck["gen"].cpu())
    for i in range(20):
        group=cases[i*10:(i+1)*10];seeds=rng.integers(2**32,size=10)
        if (tag=="P-RP")!=(i==0):continue
        assert len({c["family"] for c in group})==10
        path=out/f"before-{i+1:02}.pt";torch.save(cpu_state(net),path)
        rr=list(pool.map(episode,[(c,str(path),int(seed)) for c,seed in zip(group,seeds)]))
        save(out/f"episodes-{i+1:02}.json",[r for r,_ in rr])
        x,b,m,a,old,r=[torch.from_numpy(np.concatenate(z)) for z in zip(*(s for _,s in rr))]
        total_ticks=len(a);post=x[:,0,58]>0
        if not bool(post.any()):raise ValueError("PPO packet contains no trainable post-prefix decision")
        x,b,m,a,old,r=(v[post] for v in (x,b,m,a,old,r))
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
                    d=delta(net,weights,before,after,grad);d["behavior_discrepancy"]=discrepancy
                    save(out/"first-step.json",d)
                    np.savez_compressed(out/"panel.npz",ix=ix.numpy(),actions=aa.cpu().numpy(),old=old[ix].numpy(),
                        before=before.cpu().numpy(),after=after.cpu().numpy(),adv=ad.cpu().numpy())
                    check(d)
                first=False
        assert torch.cuda.max_memory_reserved()<=.45*2**30
        packets.append(dict(packet=i+1,maps=10,steps=total_ticks,trainable=len(a),finishes=sum(r["success"] for r,_ in rr),
                            average_reward=np.mean([r["reward"] for r,_ in rr]),peak_reserved=torch.cuda.max_memory_reserved()))
        save(out/f"packet-{i+1:02}.json",packets[-1])
    if tag=="P-RP":torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),gen=gen.get_state()),out/"resume.pt")
    torch.save(cpu_state(net),out/"frozen.pt")
    return dict(packets=packets,sha=sha(out/"frozen.pt"))
