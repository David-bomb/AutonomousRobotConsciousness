import argparse
from collections import Counter
import json
import numpy as np
import torch
from screen import HERE,FILES,PIN_DEV,PIN_TRAIN,R,lines,sha,write
from portfolio import MOVES,Policy,Selector,WIDTH,static_features
from policy import BlindView
from maze.environment import Environment,Status
from maze.levels import Level

RUN=HERE/"runs"
WARM=RUN/"G-SCREEN/frozen.pt"


def append(p,r):
    with p.open("a",encoding="utf-8") as file:file.write(json.dumps(r,ensure_ascii=False)+"\n")


def maps(tag):
    file,pin={"train":(R/"E-0020/train-t01/train.jsonl",PIN_TRAIN),"dev":(R/"E-0018/data/dev.jsonl",PIN_DEV)}[tag]
    if sha(file)!=pin:raise ValueError("unapproved maps")
    return lines(file)


def env(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def episode(row,model,noise=None,panel=False):
    scene=env(row);agent=Policy(model,noise);seq=[];ids=[];probe=None
    while scene.status is Status.RUNNING:
        v=BlindView.observe(scene.view);j,a=agent.physical(v)
        if panel and not seq:
            probe=([MOVES.index(expert(v)) for expert in agent.actors],static_features(v))
        seq.append(str(a));ids.append(j);scene.step(MOVES[a])
    if len(set(ids))!=1:raise ValueError("the expert changed during a single trajectory")
    return (dict(name=row["name"],family=row["family"],expert=ids[0],choices="".join(map(str,ids)),moves="".join(seq),
            steps=scene.steps,refuels=scene.refuels,repairs=scene.repairs,success=int(scene.status is Status.SUCCESS),
            status=scene.status.name,reward=int(scene.status is Status.SUCCESS)-.001*min(150,scene.steps)),probe)


def evaluate(out,model,tag):
    pin=json.loads((RUN/"G-LOCK/registry.json").read_text(encoding="utf-8"))
    refs=[]
    for key in list(FILES)[:4]:
        path=R/FILES[key]
        if sha(path)!=pin[key]["sha"]:raise ValueError(path)
        refs.append({r["name"]:r for r in lines(path)})
    rows=[]
    for m in maps("dev"):
        r,_=episode(m,model)
        expected=refs[r["expert"]][r["name"]]
        append(out/f"{tag}.jsonl",r)
        if any(r[k]!=expected[k] for k in ("moves","status","steps")):raise ValueError((r["name"],r["expert"]))
        rows.append(r)
    wins=[r for r in rows if r["success"]]
    result=dict(tag=tag,score=len(wins),steps=sum(r["steps"] for r in wins),choices=Counter(r["expert"] for r in rows),
                families=Counter(r["family"] for r in wins),reasons=Counter(r["status"] for r in rows),
                gains=[r["name"] for r in wins if not refs[0][r["name"]]["success"]],
                losses=[r["name"] for r in rows if not r["success"] and refs[0][r["name"]]["success"]])
    append(out/"scores.jsonl",result)
    return result


def train(out,net,opt,rng,start,end,pilot):
    excluded={r["name"] for r in lines(R/"E-0042/runs/S01/singles.jsonl")}
    rows=[r for r in maps("train") if r["name"] not in excluded]
    groups={f:[r for r in rows if r["family"]==f] for f in sorted({r["family"] for r in rows})}
    if len(rows)!=7600 or any(len(g)!=760 for g in groups.values()):raise ValueError("wrong RL panel")
    fixed=Selector(WIDTH);fixed.load_state_dict(torch.load(WARM,weights_only=True,map_location="cpu"))
    for u in range(start,end+1):
        params=[p.detach().clone() for p in net.parameters()]
        x=[];indices=[];adv=[];actions=[]
        batch=[v[rng.integers(len(v))] for v in groups.values()]
        for r in batch:
            noise=rng.gumbel(size=4)
            control,_=episode(r,fixed)
            chosen,probe=episode(r,net,noise,True)
            a,obs=probe;actions.append(a);x.append(obs);indices.append(chosen["expert"])
            diff=chosen["reward"]-control["reward"];adv.append(diff)
            append(out/"train.jsonl",dict(update=u,control=control,sampled=chosen,noise=noise.tolist(),advantage=diff,initial_actions=a))
        x=torch.as_tensor(np.stack(x),device="cuda");actions=torch.tensor(actions,device="cuda")
        selected=torch.tensor(indices,device="cuda");advantage=torch.tensor(adv,device="cuda")
        logits=net(x)/.7;before=logits.softmax(-1).detach()
        opt.zero_grad();loss=-(advantage*logits.log_softmax(-1).gather(1,selected[:,None]).squeeze(1)).mean()
        loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.));opt.step()
        with torch.no_grad():
            after=(net(x)/.7).softmax(-1)
            delta=torch.zeros(len(x),8,device="cuda").scatter_add_(1,actions,after-before)
            dp=float(delta.abs().max());dw=max(float((p-q).abs().max()) for p,q in zip(net.parameters(),params))
            de=float((after-before).abs().max())
        append(out/"updates.jsonl",dict(update=u,chosen=indices,advantages=adv,gradient=norm,weights=dw,
                                       physical=dp,experts=de,peak=torch.cuda.max_memory_reserved(),gpu=torch.cuda.get_device_name()))
        if u in (16,32,64):torch.save(net.state_dict(),out/f"rl-{u:02}.pt")
        if pilot and dp>1e-7 and dw>0:break
        if pilot and u==end:raise ValueError("no demonstrated physical probability shift")
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,update=u),out/"resume.pt")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("tag",choices=("G00","G01p","G01t","G02"));tag=parser.parse_args().tag
    out=RUN/tag;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(49003)
    model=Selector(WIDTH).eval()
    write(out/"inputs.json",dict(code={p.name:sha(p) for p in HERE.glob("*.py")},train=PIN_TRAIN,dev=PIN_DEV,teacher=sha(WARM)))
    if tag=="G00":
        with torch.no_grad():
            model.net[-1].weight.zero_();model.net[-1].bias.zero_();model.net[-1].bias[0]=1.
        evaluate(out,model,"off")
        model.load_state_dict(torch.load(WARM,weights_only=True,map_location="cpu"))
        evaluate(out,model,"supervised")
    elif tag in ("G01p","G01t"):
        model.load_state_dict(torch.load(WARM,weights_only=True,map_location="cpu"));model.cuda()
        rng=np.random.default_rng(49003);opt=torch.optim.Adam(model.parameters(),lr=.001);start=1
        if tag=="G01t":
            chk=torch.load(RUN/"G01p/resume.pt",map_location="cuda",weights_only=True)
            model.load_state_dict(chk["net"]);opt.load_state_dict(chk["opt"])
            rng.bit_generator.state=chk["rng"];start=chk["update"]+1
        train(out,model,opt,rng,start,5 if tag=="G01p" else 64,tag=="G01p")
    else:
        best=None
        for u in (16,32,64):
            path=RUN/"G01t"/f"rl-{u:02}.pt";model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            r=evaluate(out,model,f"rl-{u:02}");order=(r["score"],-r["steps"])
            if best is None or order>best:
                best=order;(out/"frozen.pt").write_bytes(path.read_bytes());write(out/"selection.json",dict(update=u,score=r["score"],sha=sha(path)))


if __name__=="__main__":main()
