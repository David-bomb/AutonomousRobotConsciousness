"""Identical optimization on paired reachable labels, and PPO from actual native rewards."""
import numpy as np
import torch
from common52 import RUN,fit,gpu,head,physical,read,rows,save,sha,state_cpu


def kl(prior,out):
    log=prior.log_softmax(-1)
    return (log.exp()*(log-out.log_softmax(-1))).sum(-1)


def evidence(m,old,before,after):
    return dict(weight=max(float((p.detach()-q).abs().max()) for p,q in zip(m.parameters(),old)),
                probability=float((before-after).abs().max()),flips=int((before.argmax(1)!=after.argmax(1)).sum()),
                panel=len(before),peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                gpu=torch.cuda.get_device_name())


def check(ev):
    if not (np.isfinite(ev["weight"]) and np.isfinite(ev["probability"]) and ev["weight"]>0
            and ev["probability"]>0 and ev["peak_reserved"]<=.45*2**30):
        raise ValueError(f"unacceptable pilot: {ev}")


def dataset(side,dirs):
    chunks=[];sizes=[]
    for d in dirs:
        for record in rows(RUN/d/"rollouts.jsonl"):
            if not record["k"]:continue
            p=RUN/d/record["name"]/(side+".npz")
            assert sha(p)==record[side+"_sha"]
            with np.load(p) as z:
                arrays=tuple(z[k] for k in ("x","b","m","lengths"))
            assert len(arrays[0])==record["k"]
            chunks.append(arrays);sizes.append(record["k"])
    return [np.concatenate(seq) for seq in zip(*chunks)],np.r_[0,np.cumsum(sizes)]


def teach_arm(out,tag,side,arm,dirs,previous,target):
    data,offset=dataset(side,dirs)
    net=head().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.01)
    rng=np.random.default_rng(52002);first=1
    if previous:
        src=RUN/previous
        assert read(src/"timing.json")["complete"]
        if previous=="D01P":check(read(src/(side+"-delta.json")))
        ck=torch.load(src/(side+"-resume.pt"),weights_only=True)
        net.load_state_dict(ck["net"]);opt.load_state_dict(ck["opt"])
        rng.bit_generator.state=ck["rng"];first=ck["step"]+1
    log=[];sample_ids=[]
    for step in range(first,target+1):
        ids=rng.integers(len(offset)-1,size=128);ix=rng.integers(offset[ids],offset[ids+1])
        sample_ids.append(np.stack((ids,ix-offset[ids])).astype(np.int32))
        x,b,m,lengths=[torch.as_tensor(a[ix],device="cuda") for a in data]
        live=m&(lengths>0)
        best=live&(lengths==lengths.masked_fill(~live,2**30).amin(1,keepdim=True))
        z=net(x,b,m);lp=z.log_softmax(1)
        loss=-lp.masked_fill(~best,-1.e4).logsumexp(1).mean()-.60*lp.masked_fill(~live,-1.e4).logsumexp(1).mean()
        loss=loss+.10*kl(b.masked_fill(~m,-1.e4),z).mean()
        if not bool(loss.isfinite()) or not bool(live.any(1).all()):raise ValueError("invalid physical label")
        if tag=="D01P":
            old=[p.detach().clone() for p in net.parameters()];before=z.detach().softmax(1)
        opt.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        if not bool(grad.isfinite()):raise ValueError("nonfinite gradient")
        opt.step()
        if step==first or step%100==0:log.append(dict(step=step,loss=float(loss.detach()),gradient=float(grad)))
        if tag=="D01P":
            with torch.no_grad():after=net(x,b,m).softmax(1)
            ev=evidence(net,old,before,after);ev.update(gradient=float(grad),loss=float(loss.detach()))
            save(out/(arm+"-delta.json"),ev)
            np.savez_compressed(out/(arm+"-panel.npz"),idx=ix,before=before.cpu().numpy(),after=after.cpu().numpy())
            check(ev)
    save(out/(arm+"-loss.json"),log)
    np.savez_compressed(out/(arm+"-sampling.npz"),ids=np.stack(sample_ids))
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,step=target),out/(arm+"-resume.pt"))
    torch.save(state_cpu(net),out/(arm+"-frozen.pt"))


def teach(out,tag):
    gpu()
    entries={"D01P":(["D01A"],None,1),"D01T":(["D01A"],"D01P",400),
             "D02T":(["D01A","D02A"],"D01T",800),
             "DXL-T":(["D01A","D02A","DXL-P","DXL-A"],"D02T",2400)}
    dirs,prev,end=entries[tag]
    for side in ("student","witness"):
        teach_arm(out,tag,side,side,dirs,prev,end)
    if tag=="DXL-T":teach_arm(out,tag,"student","small",dirs[:2],prev,end)


def simulation_schedule():
    groups={}
    for c in fit("rl"):groups.setdefault(c["family"],[]).append(c)
    assert len(groups)==10 and all(len(a)==15 for a in groups.values())
    rng=np.random.default_rng(52004)
    return [[(groups[k][i],int(rng.integers(2**32))) for k in sorted(groups)] for i in range(15)]


def train_rl(out,tag,pool):
    gpu();start=RUN/"D02T/student-frozen.pt";net=head(start).cuda()
    ref=head(start).cuda().eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.00012)
    gen=torch.Generator().manual_seed(52004)
    if tag=="D04T":
        assert read(RUN/"D04P/timing.json")["complete"]
        check(read(RUN/"D04P/delta-01.json"));check(read(RUN/"D04P/first-step.json"))
        ck=torch.load(RUN/"D04P/resume.pt",weights_only=True)
        net.load_state_dict(ck["net"]);opt.load_state_dict(ck["opt"]);gen.set_state(ck["rng"].cpu())
    for i,group in enumerate(simulation_schedule(),1):
        if (tag=="D04P")!=(i==1):continue
        path=out/f"before-{i:02}.pt";torch.save(state_cpu(net),path)
        rr=list(pool.map(physical,[(c,str(path),seed) for c,seed in group]))
        save(out/f"episodes-{i:02}.json",[row[0] for row in rr])
        x,b,m,a,old,r,prob=[torch.from_numpy(np.concatenate(z)) for z in zip(*(row[1] for row in rr))]
        if i==1:
            np.savez_compressed(out/"sampled-probabilities.npz",actions=a.numpy(),legal=m.numpy(),p=prob.numpy(),logp=old.numpy())
        adv=(r-r.mean())/(r.std(unbiased=False)+1e-8)
        px,pb,pm=x[:128].cuda(),b[:128].cuda(),m[:128].cuda()
        old_weights=[v.detach().clone() for v in net.parameters()]
        with torch.no_grad():before=(net(px,pb,pm)/.7).softmax(1)
        first=True
        for epoch in range(2):
            for ix in torch.randperm(len(a),generator=gen).split(128):
                xx,bb,mm,aa=x[ix].cuda(),b[ix].cuda(),m[ix].cuda(),a[ix].cuda()
                z=net(xx,bb,mm)/.7
                with torch.no_grad():rz=ref(xx,bb,mm)/.7
                lp=z.log_softmax(1).gather(1,aa[:,None]).squeeze(1);ratio=(lp-old[ix].cuda()).exp()
                ad=adv[ix].cuda();loss=-torch.minimum(ratio*ad,ratio.clamp(.8,1.2)*ad).mean()+.05*kl(rz,z).mean()
                opt.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1)
                if not bool(grad.isfinite()):raise ValueError("nonfinite RL gradient")
                opt.step()
                if i==1 and first:
                    with torch.no_grad():after=(net(px,pb,pm)/.7).softmax(1)
                    ev=evidence(net,old_weights,before,after);ev["gradient"]=float(grad)
                    save(out/"first-step.json",ev);check(ev)
                    np.savez_compressed(out/"first-step-panel.npz",before=before.cpu().numpy(),after=after.cpu().numpy())
                first=False
        with torch.no_grad():after=(net(px,pb,pm)/.7).softmax(1)
        ev=evidence(net,old_weights,before,after);ev.update(steps=len(a))
        save(out/f"delta-{i:02}.json",ev)
        if ev["peak_reserved"]>.45*2**30:raise ValueError("GPU cap")
        if i==1:
            check(ev);torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=gen.get_state()),out/"resume.pt")
    if tag=="D04T":torch.save(state_cpu(net),out/"frozen.pt")
