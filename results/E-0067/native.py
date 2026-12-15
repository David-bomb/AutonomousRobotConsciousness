from collections import Counter
from common import *
from torch.nn import functional as F


def episode(m,row,rng=None):
    p=Policy(m);e=environment(row);moves=[];data=[];eligible=changed=0
    device=next(m.adjust.parameters()).device
    while e.status is Status.RUNNING:
        v=BlindView.observe(e.view);x,base,_=p.inputs(v);original=int(base.argmax())
        if x is None:
            a=original
        else:
            with torch.no_grad():
                u=torch.as_tensor(x,device=device);s=torch.as_tensor(base,device=device)
                logits,_=m(u,s);probs=(logits/.65).softmax(-1).cpu().numpy()
            if rng is None:a=int(logits.argmax())
            else:
                weights=probs.astype(float);weights/=weights.sum();a=int(rng.choice(8,p=weights))
                data.append((x,base,a))
            changed+=int(a!=original);eligible+=1
        moves.append(str(a));e.step(MOVES[a])
    return dict(name=row["name"],family=row["family"],status=e.status.name,success=int(e.status is Status.SUCCESS),
                steps=e.steps,moves="".join(moves),refuels=e.refuels,repairs=e.repairs,eligible=eligible,changed=changed,
                reward=float(e.status is Status.SUCCESS)-.0005*min(200,e.steps)),data


def evaluate(m,out,tag,baseline=False):
    bank=read(admitted(DEV));reference={r["name"]:r for r in read(admitted(REF))}
    result=Counter();fam=Counter();gain=[];loss=[];stops=Counter()
    for row in bank:
        r,_=episode(m,row);ref=reference[row["name"]]
        if baseline:
            for name in ("moves","steps","status","refuels","repairs","success"):
                if r[name]!=ref[name]:raise ValueError((row["name"],name))
        for key in ("eligible","changed","success"):result[key]+=r[key]
        result["compatible_maps"]+=int(r["eligible"]>0);result["changed_maps"]+=int(r["changed"]>0)
        if r["success"]:result["success_steps"]+=r["steps"]
        fam[r["family"]]+=r["success"];stops[r["status"]]+=1
        if r["success"]>ref["success"]:gain.append(r["name"])
        if r["success"]<ref["success"]:loss.append(r["name"])
        append(out/(tag+".jsonl"),r)
    record=dict(tag=tag,**result,families=fam,stops=stops,gained=gain,lost=loss)
    append(out/"scores.jsonl",record)
    return record


def update(m,out,pilot):
    warm=RUN/"W03/frozen.pt"
    fixed=initial();fixed.load_state_dict(torch.load(warm,map_location="cpu",weights_only=True))
    m.load_state_dict(fixed.state_dict());m.adjust.cuda();m.recognize.cuda().requires_grad_(False)
    opt=torch.optim.Adam(m.adjust.parameters(),lr=.0005)
    rnd=[np.random.default_rng(s) for s in (67004,67005,67006)]
    start=1
    if not pilot:
        state=torch.load(RUN/"W04p/resume.pt",map_location="cpu",weights_only=True)
        m.load_state_dict(state["model"]);opt.load_state_dict(state["opt"])
        for gen,st in zip(rnd,state["rng"]):gen.bit_generator.state=st
        start=state["u"]+1
    bank=read(admitted(BANK));ids=sum(split()["rl"],[])
    baffles=[i for i in ids if bank[i]["family"]=="baffles"]
    others=[i for i in ids if bank[i]["family"]!="baffles"]
    for u in range(start,6 if pilot else 33):
        old=[p.detach().clone() for p in m.adjust.parameters()];checks=[];opt.zero_grad()
        for i in np.r_[rnd[0].choice(baffles,4,replace=False),rnd[0].choice(others,8,replace=False)]:
            row=bank[i];ref,_=episode(fixed,row,rnd[2]);actual,data=episode(m,row,rnd[1])
            adv=actual["reward"]-ref["reward"]
            append(out/"episodes.jsonl",dict(u=u,control=ref,train=actual,advantage=adv))
            if not data:continue
            features,priors,acts=zip(*data)
            x,s=[torch.as_tensor(np.stack(v),device="cuda") for v in (features,priors)]
            a=torch.as_tensor(acts,device="cuda")[:,None]
            logits=m(x,s)[0]/.65
            (-adv/12/len(data)**.5*F.log_softmax(logits,-1).gather(1,a).sum()).backward()
            checks.append((x[:32],s[:32],logits[:32].detach().softmax(-1)))
        grad=float(torch.nn.utils.clip_grad_norm_(m.adjust.parameters(),1.));opt.step()
        with torch.no_grad():
            dw=max(float((p-t).abs().max()) for p,t in zip(m.adjust.parameters(),old))
            dp=max((float(((m(x,s)[0]/.65).softmax(-1)-orig).abs().max()) for x,s,orig in checks),default=0.)
        peak=torch.cuda.max_memory_reserved()
        append(out/"updates.jsonl",dict(u=u,gradient=grad,weights=dw,physical_probability=dp,gpu=torch.cuda.get_device_name(),
                                       device=str(next(m.adjust.parameters()).device),peak=peak))
        if peak>.45*1024**3:raise ValueError("GPU memory envelope exceeded")
        if u in (8,16,32):torch.save(m.state_dict(),out/f"rl-{u:02}.pt")
        if pilot and min(dw,dp)>0:break
        if pilot and u==5:
            write(out/"closed.json",dict(reason="zero physical influence through five batches"));return
    torch.save(dict(u=u,model=m.state_dict(),opt=opt.state_dict(),rng=[g.bit_generator.state for g in rnd]),out/"resume.pt")


def main():
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("W00","W03","W04p","W04t","W05"))
    tag=p.parse_args().tag;out=output(tag);torch.set_num_threads(1);m=initial()
    if tag=="W00":evaluate(m,out,"zero",True);return
    if tag=="W03":
        m.load_state_dict(torch.load(RUN/"W02t/frozen.pt",map_location="cpu",weights_only=True));best=None
        for gain,equal in ((.5,False),(1.,False),(1.,True)):
            m.gain.fill_(gain);m.equal.fill_(equal)
            r=evaluate(m,out,"equal" if equal else "gain-"+str(gain));rank=(r["success"],-r["success_steps"],-gain)
            if not equal and (best is None or rank>best):
                best=rank;torch.save(m.state_dict(),out/"frozen.pt")
                write(out/"selection.json",dict(gain=gain,score=r["success"],sha=sha(out/"frozen.pt")))
    if tag in ("W04p","W04t"):update(m,out,tag=="W04p")
    if tag=="W05":
        best=None
        for u in (8,16,32):
            f=RUN/"W04t"/f"rl-{u:02}.pt";m.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
            r=evaluate(m,out,f"rl-{u:02}");rank=(r["success"],-r["success_steps"],-u)
            if best is None or rank>best:
                best=rank;(out/"frozen.pt").write_bytes(f.read_bytes())
                write(out/"selection.json",dict(u=u,score=r["success"],sha=sha(f)))


if __name__=="__main__":main()
