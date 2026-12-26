"""Direct physical imitation and native-episode PPO."""
from core42 import *
import torch.nn.functional as F

def kl(before,after):
    log=before.log_softmax(-1)
    return (log.exp()*(log-after.log_softmax(-1))).sum(-1)

def update_evidence(m,pars,before,after):
    return dict(weight=max(float((p.detach()-v).abs().max()) for p,v in zip(m.parameters(),pars)),
             probability=float((before-after).abs().max()),changed=int((before.argmax(-1)!=after.argmax(-1)).sum()),
             panel=len(before),peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
             gpu=torch.cuda.get_device_name())

class Routes:
    def __init__(self):
        seq=lines(RUN/"S03/labels.jsonl");self.fit=[];self.held=[]
        self.data={};self.off=[]
        for r in seq:
            if not r["success"]:continue
            i=r["i"];p=RUN/"S03"/f"route-{i:04}.npz";assert sha(p)==r["sha256"]
            with np.load(p) as z:
                self.data[i]=tuple(z[k] for k in ("x","b","m","y"))
            arr=self.data[i]
            (self.fit if r["subset"]=="fit" else self.held).append(i)
            if r["subset"]=="fit":
                self.off.extend((i,int(j)) for j in np.flatnonzero(arr[3]!=arr[1].argmax(1)))
        self.meta={r["i"]:r for r in seq if r["success"]}

    def sample(self,rng):
        pairs=[]
        for _ in range(128 if self.off else 256):
            i=int(rng.choice(self.fit));pairs.append((i,int(rng.integers(len(self.data[i][3])))))
        if self.off:pairs.extend(self.off[int(j)] for j in rng.integers(len(self.off),size=128))
        x,b,m,y=[torch.from_numpy(np.stack([self.data[i][k][j] for i,j in pairs])).cuda() for k in range(4)]
        return x.float(),b,m,y.long()

    @torch.no_grad()
    def metrics(self,net):
        rows=[]
        for i in self.held:
            x,b,m,y=self.data[i]
            z=torch.cat([net(torch.from_numpy(x[j:j+256]).cuda().float(),torch.from_numpy(b[j:j+256]).cuda(),
                             torch.from_numpy(m[j:j+256]).cuda()).cpu() for j in range(0,len(y),256)]).numpy()
            a=z.argmax(1);match=a==y
            bad=np.flatnonzero(~match);switch=[s for s,_ in self.meta[i]["schedule"][1:]]
            after=match[switch[0]+1:] if switch else match[:0]
            rows.append(dict(name=self.meta[i]["name"],n=len(y),correct=int(match.sum()),
                             base_correct=int((b.argmax(1)==y).sum()),first_mismatch=int(bad[0]) if len(bad) else None,
                             switches=len(switch),correct_at_switch=sum(bool(match[j]) for j in switch),
                             after_switch=len(after),correct_after_switch=int(after.sum()),
                             new=self.meta[i]["new"]))
        return rows

def teach(out,more):
    gpu();net=model().cuda();ds=Routes();opt=torch.optim.AdamW(net.parameters(),lr=.001)
    rng=np.random.default_rng(42004);start=0
    if more:
        assert read(RUN/"S04P/timing.json")["complete"]
        ev=read(RUN/"S04P/delta.json")
        assert ev["weight"]>0 and ev["probability"]>0 and ev["peak_reserved"]<=.45*2**30
        s=torch.load(RUN/"S04P/state.pt",weights_only=False)
        net.load_state_dict(s["net"]);opt.load_state_dict(s["opt"]);rng.bit_generator.state=s["rng"];start=1
    log=[]
    for step in range(start,800 if more else 1):
        x,b,mask,y=ds.sample(rng);z=net(x,b,mask)
        if not more:
            pars=[v.detach().clone() for v in net.parameters()];before=z.detach().softmax(-1)
        loss=F.cross_entropy(z,y)+.05*kl(b.masked_fill(~mask,-1e5),z).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        if step%50==0 or step==799:log.append(dict(update=step+1,loss=float(loss.detach())))
        if not more:
            with torch.no_grad():after=net(x,b,mask).softmax(-1)
            evidence=update_evidence(net,pars,before,after);save(out/"delta.json",evidence)
            assert evidence["weight"]>0 and evidence["probability"]>0 and evidence["peak_reserved"]<=.45*2**30
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"state.pt")
            print(evidence,flush=True)
    save(out/"loss.json",log)
    if more:
        torch.save({k:v.cpu() for k,v in net.state_dict().items()},out/"frozen.pt")
        save(out/"held-agreement.json",ds.metrics(net))

def schedule():
    blocked={c["name"] for c,_ in panel()};by={};rng=random.Random(42006)
    for c in bank(T01):
        if c["name"] not in blocked:by.setdefault(c["family"],[]).append(c)
    for rows in by.values():rng.shuffle(rows)
    return [[(by[f].pop(),rng.randrange(2**32)) for f in sorted(by)] for i in range(20)]

def learn(out,pool,more):
    gpu();base=RUN/"S04T/frozen.pt";ref=model(base).cuda().eval().requires_grad_(False)
    net=model(base).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.00015)
    gen=torch.Generator().manual_seed(42006)
    if more:
        assert read(RUN/"S06P/timing.json")["complete"]
        ev=read(RUN/"S06P/delta-01.json")
        assert ev["weight"]>0 and ev["probability"]>0 and ev["peak_reserved"]<=.45*2**30
        state=torch.load(RUN/"S06P/state.pt",weights_only=True);net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"]);gen.set_state(state["rng"].cpu())
    for i,group in enumerate(schedule(),1):
        if (more and i==1) or (not more and i!=1):continue
        path=out/f"before-{i:02}.pt";torch.save({k:v.cpu() for k,v in net.state_dict().items()},path)
        rr=list(pool.map(student_episode,[(c,str(path),s) for c,s in group]))
        save(out/f"episodes-{i:02}.json",[row[0] for row in rr])
        x,b,m,a,old,r=[torch.from_numpy(np.concatenate(z)) for z in zip(*(row[1] for row in rr))]
        adv=(r-r.mean())/(r.std(unbiased=False)+1e-8)
        n=min(128,len(a));px,pb,pm=x[:n].cuda(),b[:n].cuda(),m[:n].cuda()
        pars=[v.detach().clone() for v in net.parameters()]
        with torch.no_grad():before=(net(px,pb,pm)/.7).softmax(-1)
        ratio_error=None
        for e in range(2):
            for ix in torch.randperm(len(a),generator=gen).split(128):
                xx,bb,mm,aa=x[ix].cuda(),b[ix].cuda(),m[ix].cuda(),a[ix].cuda()
                z=net(xx,bb,mm)/.7
                with torch.no_grad():ref_z=ref(xx,bb,mm)/.7
                lp=z.log_softmax(-1).gather(1,aa[:,None]).squeeze(1)
                ratio=(lp-old[ix].cuda()).exp();ad=adv[ix].cuda()
                first_update=ratio_error is None
                if first_update:ratio_error=float((ratio.detach()-1).abs().max())
                loss=-torch.minimum(ratio*ad,ratio.clamp(.8,1.2)*ad).mean()+.05*kl(ref_z,z).mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
                if i==1 and first_update:
                    with torch.no_grad():first=(net(px,pb,pm)/.7).softmax(-1)
                    initial=update_evidence(net,pars,before,first)
                    save(out/"first-optimizer-step.json",initial)
                    assert initial["weight"]>0 and initial["probability"]>0 and initial["peak_reserved"]<=.45*2**30
        with torch.no_grad():after=(net(px,pb,pm)/.7).softmax(-1)
        evidence=update_evidence(net,pars,before,after);evidence.update(steps=len(a),ratio_error=ratio_error)
        save(out/f"delta-{i:02}.json",evidence);print(i,evidence,flush=True)
        assert evidence["peak_reserved"]<=.45*2**30
        if i==1:
            assert evidence["weight"]>0 and evidence["probability"]>0
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=gen.get_state()),out/"state.pt")
    if more:
        torch.save({k:v.cpu() for k,v in net.state_dict().items()},out/"frozen.pt")
        save(out/"held-agreement.json",Routes().metrics(net))
