import argparse
from collections import Counter

from common import *
from metric import Encoder,MODES
from maze.environment import Status


def episode(m,row,mode,rng=None):
    env=native(row);enc=Encoder(m,mode)
    device=next(m.route.parameters()).device
    actions=[];training=[]
    while env.status is Status.RUNNING:
        features,prior=enc.encode(BlindView.observe(env.view))
        with torch.no_grad():
            logits=m(torch.as_tensor(features,device=device),torch.as_tensor(prior,device=device))
        if rng is None:choice=int(logits.argmax())
        else:
            p=(logits/.7).softmax(-1).cpu().numpy().astype(float)
            choice=int(rng.choice(8,p=p/p.sum()))
            training.append((features,prior,choice))
        actions.append(str(choice));env.step(MOVES[choice])
    return dict(name=row["name"],family=row["family"],status=env.status.name,
                success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(actions),
                refuels=env.refuels,repairs=env.repairs,
                reward=float(env.status is Status.SUCCESS)-.001*min(env.steps,150)),training


def evaluate(m,mode,out,tag):
    reference={r["name"]:r for r in read(admitted(REF))}
    result=[]
    for row in read(admitted(DEV)):
        r,_=episode(m,row,mode);append(out/f"{tag}.jsonl",r);result.append(r)
        if mode=="off" and any(r[k]!=reference[r["name"]][k] for k in ("moves","steps","status","refuels","repairs")):
            raise ValueError(("I02 changed",r["name"]))
    wins=[r for r in result if r["success"]]
    score=dict(tag=tag,mode=mode,score=len(wins),steps=sum(r["steps"] for r in wins),
               stops=Counter(r["status"] for r in result),families=Counter(r["family"] for r in wins),
               gained=[r["name"] for r in wins if not reference[r["name"]]["success"]],
               lost=[r["name"] for r in result if not r["success"] and reference[r["name"]]["success"]])
    append(out/"scores.jsonl",score)
    return score


def train(m,out,pilot):
    data=read(admitted(TRAIN));split=load_split()["rl"]
    warm=RUN/"M03/frozen.pt"
    fixed=initial();fixed.load_state_dict(torch.load(warm,map_location="cpu",weights_only=True))
    m.load_state_dict(fixed.state_dict());m.route.cuda();m.cost.requires_grad_(False)
    mode=MODES[int(m.variant)]
    opt=torch.optim.Adam(m.route.parameters(),lr=.001)
    maps=np.random.default_rng(59004);actions=np.random.default_rng(59005);start=1
    if not pilot:
        resume=torch.load(RUN/"M04p/resume.pt",map_location="cpu",weights_only=True)
        m.load_state_dict(resume["net"]);opt.load_state_dict(resume["opt"])
        start=resume["u"]+1;maps.bit_generator.state=resume["maps"];actions.bit_generator.state=resume["actions"]
    for u in range(start,6 if pilot else 33):
        old=[v.detach().clone() for v in m.route.parameters()];checks=[];returns=[];opt.zero_grad()
        for i in maps.choice(split,12,replace=False):
            row=data[int(i)];b,_=episode(fixed,row,mode);s,items=episode(m,row,mode,actions)
            adv=s["reward"]-b["reward"];returns.append(adv)
            append(out/"episodes.jsonl",dict(update=u,baseline=b,sampled=s,advantage=adv))
            features,priors,choices=zip(*items)
            x,p=(torch.as_tensor(np.stack(v),device="cuda") for v in (features,priors))
            a=torch.as_tensor(choices,device="cuda")[:,None]
            logits=m(x,p)/.7
            (-adv/12*logits.log_softmax(-1).gather(1,a).sum()).backward()
            checks.append((x[:16],p[:16],logits[:16].detach().softmax(-1)))
        grad=float(torch.nn.utils.clip_grad_norm_(m.route.parameters(),1.));opt.step()
        with torch.no_grad():
            dw=max(float((v-q).abs().max()) for v,q in zip(m.route.parameters(),old))
            dp=max(float(((m(x,p)/.7).softmax(-1)-previous).abs().max()) for x,p,previous in checks)
        append(out/"updates.jsonl",dict(update=u,advantages=returns,weights=dw,physical_probabilities=dp,
                                      gradient=grad,gpu=torch.cuda.get_device_name(),device="cuda",peak=torch.cuda.max_memory_reserved()))
        if u in (8,16,32):torch.save(m.state_dict(),out/f"rl-{u:02}.pt")
        if pilot and min(dw,dp)>0:break
        if pilot and u==5:
            write(out/"closed.json",dict(reason="no physical update after five batches"))
            return
    torch.save(dict(net=m.state_dict(),opt=opt.state_dict(),maps=maps.bit_generator.state,
                    actions=actions.bit_generator.state,u=u),out/"resume.pt")


def main():
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("M00","M03","M04p","M04t","M05"))
    tag=p.parse_args().tag;out=output(tag);torch.set_num_threads(1);m=initial()
    if tag=="M00":evaluate(m,"off",out,"baseline")
    if tag=="M03":
        m.cost.load_state_dict(torch.load(RUN/"M01t/frozen.pt",weights_only=True,map_location="cpu"))
        best=None
        for j,mode in enumerate(MODES):
            score=evaluate(m,mode,out,mode);rank=(score["score"],-score["steps"],-j)
            if best is None or rank>best:
                best=rank;m.variant.fill_(j);torch.save(m.state_dict(),out/"frozen.pt")
                write(out/"selection.json",dict(mode=mode,score=score["score"],sha=sha(out/"frozen.pt")))
    if tag in ("M04p","M04t"):train(m,out,tag=="M04p")
    if tag=="M05":
        best=None
        for u in (8,16,32):
            path=RUN/"M04t"/f"rl-{u:02}.pt"
            m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            score=evaluate(m,MODES[int(m.variant)],out,f"rl-{u:02}");rank=(score["score"],-score["steps"],-u)
            if best is None or rank>best:
                best=rank;(out/"frozen.pt").write_bytes(path.read_bytes())
                write(out/"selection.json",dict(update=u,mode=MODES[int(m.variant)],score=score["score"],sha=sha(path)))


if __name__=="__main__":main()
