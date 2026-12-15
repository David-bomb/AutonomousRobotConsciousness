"""Z00 and Z02–Z04. Dense spatial features only use the typed observation."""
import argparse
import json

from common import RUNS,append,bank,evaluate,initial,np,output,torch,trip,write


def load(net,path,device="cpu"):
    net.load_state_dict(torch.load(path,weights_only=True,map_location=device))


def training(net,opt,rng,start,end,out):
    held=set(json.loads((RUNS/"Z01d/split.json").read_bytes())["held"])
    data=[r for r in bank("train") if r["name"] not in held]
    families={f:[r for r in data if r["family"]==f] for f in sorted({r["family"] for r in data})}
    for u in range(start,end+1):
        states={k:v.detach().clone() for k,v in net.named_parameters() if v.requires_grad}
        panel=[]
        opt.zero_grad()
        sample=[records[i] for records in families.values() for i in rng.choice(len(records),size=2,replace=False)]
        for row in sample:
            result,items=trip(row,net,rng)
            reward=result["success"]-.001*min(150,result["steps"])
            append(out/"train.jsonl",dict(**result,update=u,reward=reward))
            if not items:
                continue
            xx,ss,tt,aa=zip(*items)
            inputs=[torch.as_tensor(np.stack(a),device="cuda") for a in (xx,ss,tt)]
            actions=torch.tensor(aa,device="cuda")[:,None]
            logits=net(*inputs)
            loss=-(reward-.5)*(logits/.65).log_softmax(-1).gather(1,actions).sum()/len(sample)
            loss.backward()
            panel.append(([a[:12] for a in inputs],logits[:12].detach()))
        norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.))
        opt.step()
        with torch.no_grad():
            change=max(float((p-states[k]).abs().max()) for k,p in net.named_parameters() if k in states)
            after=[net(*args) for args,_ in panel]
            diff=max(float((v-old).abs().max()) for v,(_,old) in zip(after,panel))
            dp=max(float(((v/.65).softmax(-1)-(old/.65).softmax(-1)).abs().max()) for v,(_,old) in zip(after,panel))
            flips=sum(int((v.argmax(-1)!=old.argmax(-1)).sum()) for v,(_,old) in zip(after,panel))
        append(out/"updates.jsonl",dict(update=u,weights=change,logits=diff,probabilities=dp,flips=flips,
            norm=norm,device="cuda",gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()))
        if u==1 and (change<=0 or dp<=0):
            raise RuntimeError("no demonstrated RL change")
        if u in (4,8,12):
            torch.save(net.state_dict(),out/f"rl-{u:02}.pt")
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"resume.pt")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",choices=("Z00","Z02","Z03P","Z03T","Z04","Z04a"))
    tag=parser.parse_args().run
    out=output(tag)
    net=initial()
    if tag=="Z00":
        torch.save(net.state_dict(),out/"initial.pt")
        evaluate(net.eval(),out,"initial")
        previous=RUNS.parents[1]/"E-0020/itinerary/runs/I02/rl-08.jsonl"
        ref={r["name"]:r for r in (json.loads(s) for s in previous.read_text(encoding="utf-8").splitlines())}
        diff=[]
        for line in (out/"initial.jsonl").read_text(encoding="utf-8").splitlines():
            r=json.loads(line);v=ref[r["name"]]
            if (r["moves"],r["status"])!=(v["moves"],v["status"]):diff.append(r["name"])
        write(out/"base-comparison.json",dict(maps=len(ref),differences=diff))
        return
    if tag=="Z02":
        load(net,RUNS/"Z01T/frozen.pt")
        best=None
        for strength in (.5,1.5,3.):
            net.strength.fill_(strength)
            score=evaluate(net.eval(),out,f"strength-{strength:.1f}")
            if best is None or score>best:
                best=score;torch.save(net.state_dict(),out/"frozen.pt")
        return
    if tag in ("Z03P","Z03T"):
        load(net,RUNS/"Z02/frozen.pt")
        net.layout.requires_grad_(False)
        net.cuda()
        opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=.003)
        rng=np.random.default_rng(32003)
        if tag=="Z03P":
            torch.save(net.state_dict(),out/"before.pt")
            training(net,opt,rng,1,1,out)
        else:
            chk=torch.load(RUNS/"Z03P/resume.pt",map_location="cuda",weights_only=True)
            net.load_state_dict(chk["net"]);opt.load_state_dict(chk["opt"]);rng.bit_generator.state=chk["rng"]
            training(net,opt,rng,2,12,out)
        return
    if tag=="Z04a":
        load(net,RUNS/"Z04/frozen.pt")
        evaluate(net.eval(),out,"absent",absent=True)
        return
    best=None
    for u in (4,8,12):
        path=RUNS/"Z03T"/f"rl-{u:02}.pt"
        load(net,path)
        score=evaluate(net.eval(),out,f"rl-{u:02}")
        if best is None or score>best:
            best=score;(out/"frozen.pt").write_bytes(path.read_bytes())


if __name__=="__main__":
    main()
