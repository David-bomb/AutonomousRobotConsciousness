import argparse
from collections import Counter

from common import *
from switch import Policy
from torch.nn import functional as F


def load_panel():
    spl=split();original_size=json.loads((RUN/"K01p/budget.json").read_text(encoding="utf-8"))["fit"]
    n=original_size or 400
    phase="K01t" if original_size else "K01t-b"
    fit=[i for group in spl["fit"] for i in group[:n//10]]
    ids=fit+spl["tune"]+spl["held"];expected=set(ids)
    if len(expected)!=len(ids):raise ValueError("panel overlap")
    all_rows={}
    for folder in ("K01p",phase+"-0",phase+"-1"):
        group=read(RUN/folder/"maps.jsonl")
        for r in group:
            i=r["index"]
            if i in all_rows or i not in expected:raise ValueError(("panel duplicate",i))
            if [x["program"] for x in r["programs"]]!=list(range(16)):raise ValueError("incomplete programs")
            all_rows[i]=r
    if set(all_rows)!=expected:raise ValueError("incomplete physical panel")
    return all_rows,{"fit":fit,"tune":spl["tune"],"held":spl["held"]}


def materialize(panel,ids):
    examples=[panel[i] for i in ids]
    return np.array([s["x"] for s in examples],np.float32),np.array([[v["success"] for v in s["programs"]] for s in examples],np.float32)


@torch.no_grad()
def choose(m,panel,ids):
    x,_=materialize(panel,ids)
    result=m(torch.as_tensor(x,device=next(m.net.parameters()).device)).argmax(-1).cpu().tolist()
    chosen=[panel[i]["programs"][j] for i,j in zip(ids,result)]
    return dict(score=sum(r["success"] for r in chosen),steps=sum(r["steps"] for r in chosen if r["success"]),
                choices=Counter(result),switched=sum(r["switch_at"] is not None for r in chosen)),chosen


def action_prob(m,x,commands):
    device=next(m.net.parameters()).device
    with torch.no_grad():prob=(m(torch.as_tensor(x,device=device,dtype=torch.float32))/.65).softmax(-1).cpu().numpy()
    return np.bincount(commands[:len(prob)],weights=prob,minlength=8)


def probe(m,panel):
    db=read(admitted(BANK))
    for i in split()["pilot"]:
        _,cmd=run_program(m,db[i],0,physical_probe=True)
        if cmd is not None and len(set(cmd[:int(m.count)]))>1:return panel[i]["x"],cmd
    raise ValueError("no physical disagreement for pilot")


def fit_stage(out,pilot,count):
    panel,groups=load_panel();m=initial();m.count.fill_(count);m.net.cuda()
    opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.001);rng=np.random.default_rng(64002)
    start=1
    if not pilot:
        obj=torch.load(RUN/f"K02p-{count}"/"resume.pt",weights_only=True,map_location="cpu")
        m.net.load_state_dict(obj["net"]);opt.load_state_dict(obj["opt"]);rng.bit_generator.state=obj["rng"];start=2
    x,y=materialize(panel,groups["fit"]);x=torch.as_tensor(x,device="cuda");y=torch.as_tensor(y[:,:count],device="cuda")
    if pilot:
        original=[p.detach().clone() for p in m.net.parameters()];pr_x,cmd=probe(m,panel)
        before=action_prob(m,pr_x,cmd)
    for u in range(start,2 if pilot else 4001):
        ids=rng.choice(len(x),64,replace=False)
        scores=m(x[ids]);target=y[ids]
        pairs=(target[:,:,None]>target[:,None,:])
        diff=scores[:,:,None]-scores[:,None,:]
        ranking=(F.softplus(-diff)*pairs).sum((1,2))/pairs.sum((1,2)).clamp_min(1)
        loss=F.binary_cross_entropy_with_logits(scores,target)+.3*ranking.mean()
        opt.zero_grad();loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(m.net.parameters(),1.));opt.step()
        if pilot or u%100==0:append(out/"updates.jsonl",dict(update=u,loss=float(loss.detach()),gradient=grad))
        if not pilot and u in (1000,2000,4000):
            s,_=choose(m,panel,groups["tune"]);append(out/"tune.jsonl",dict(update=u,**s))
            torch.save(m.net.state_dict(),out/f"net-{u:04}.pt")
    if pilot:
        after=action_prob(m,pr_x,cmd)
        dw=max(float((p-q).abs().max()) for p,q in zip(m.net.parameters(),original));dp=float(np.max(np.abs(after-before)))
        write(out/"result.json",dict(weights=dw,probability=dp,before=before.tolist(),after=after.tolist(),
                                    commands=cmd.tolist(),gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_reserved()))
        if min(dw,dp)<=0:raise ValueError("no intervention on a physical distribution")
        torch.save(dict(net=m.net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"resume.pt")
    else:
        best=max(read(out/"tune.jsonl"),key=lambda s:(s["score"],-s["steps"],-s["update"]))
        m.net.load_state_dict(torch.load(out/f'net-{best["update"]:04}.pt',map_location="cpu",weights_only=True))
        torch.save(m.state_dict(),out/"frozen.pt");write(out/"result.json",dict(selection=best,sha=sha(out/"frozen.pt")))


def load_warm(count):
    m=initial();m.load_state_dict(torch.load(RUN/f"K02t-{count}"/"frozen.pt",weights_only=True,map_location="cpu"))
    return m


def held(out):
    panel,groups=load_panel();ids=groups["held"];oracle={};result={}
    for count in (4,16):
        score,selected=choose(load_warm(count),panel,ids)
        for r in selected:append(out/f"selected-{count}.jsonl",r)
        available={i for i in ids if any(r["success"] for r in panel[i]["programs"][:count])}
        oracle[count]=available;result[count]=dict(**score,ceiling=len(available),missed_available=len(available)-score["score"])
    constants=[sum(panel[i]["programs"][j]["success"] for i in ids) for j in range(4)]
    assert oracle[4]<=oracle[16]
    write(out/"result.json",dict(panel=len(ids),constants=constants,arms=result,
                                 additional=[panel[i]["name"] for i in sorted(oracle[16]-oracle[4])]))


def evaluate(m,out,tag):
    result=[]
    for row in read(admitted(DEV)):
        e=environment(row);policy=Policy(m);commands=[];chosen=None;at=None
        while e.status is Status.RUNNING:
            v=BlindView.observe(e.view);p=policy.program_for(v)
            if chosen is None:chosen=p
            if p!=chosen:raise ValueError("program changed with mutable observation")
            a=policy(v)
            if at is None and expert_index(p,flags(v))!=PROGRAMS[p][0]:at=e.steps
            commands.append(str(MOVES.index(a)));e.step(a)
        r=dict(**record(e,"".join(commands),row),program=chosen,switch_at=at)
        append(out/f"{tag}.jsonl",r);result.append(r)
    success=[r for r in result if r["success"]]
    score=dict(tag=tag,score=len(success),steps=sum(r["steps"] for r in success),families=Counter(r["family"] for r in success),
               stops=Counter(r["status"] for r in result),choices=Counter(r["program"] for r in result),
               switched=sum(r["switch_at"] is not None for r in result))
    if tag.startswith("rl-"):
        warm={s["name"] for s in read(RUN/"K04/selector-16.jsonl") if s["success"]}
        current={s["name"] for s in success};score.update(gained=sorted(current-warm),lost=sorted(warm-current))
    append(out/"scores.jsonl",score)
    return score


def train(m,out,pilot):
    fixed=load_warm(16);m.load_state_dict(fixed.state_dict());m.net.cuda()
    db=read(admitted(BANK));ids=split()["rl"]
    opt=torch.optim.Adam(m.net.parameters(),lr=.0005)
    maps=np.random.default_rng(64005);choices=np.random.default_rng(64006);start=1
    if not pilot:
        resume=torch.load(RUN/"K05p/resume.pt",map_location="cpu",weights_only=True);m.net.load_state_dict(resume["net"])
        opt.load_state_dict(resume["opt"]);maps.bit_generator.state=resume["maps"];choices.bit_generator.state=resume["choices"];start=resume["u"]+1
    for u in range(start,6 if pilot else 65):
        old=[p.detach().clone() for p in m.net.parameters()];opt.zero_grad();probes=[];advantages=[]
        for i in maps.choice(ids,16,replace=False):
            row=db[i];v=BlindView.observe(environment(row).view)
            x=np.asarray(static_features(v),np.float32);xt=torch.as_tensor(x,device="cuda")
            logits=m(xt)/.65
            prob=logits.detach().softmax(-1).cpu().numpy().astype(float)
            sampled=int(choices.choice(len(prob),p=prob/prob.sum()))
            with torch.no_grad():reference=int(fixed(torch.from_numpy(x)).argmax())
            s,cmd=run_program(m,row,sampled,physical_probe=not probes)
            b,_=run_program(fixed,row,reference)
            adv=s["reward"]-b["reward"];advantages.append(adv)
            (-adv/16*logits.log_softmax(-1)[sampled]).backward()
            if cmd is not None:probes.append((x,cmd,action_prob(m,x,cmd)))
            append(out/"episodes.jsonl",dict(update=u,sampled=s,baseline=b,advantage=adv))
        grad=float(torch.nn.utils.clip_grad_norm_(m.net.parameters(),1.));opt.step()
        dw=max(float((p-q).abs().max()) for p,q in zip(m.net.parameters(),old))
        dp=max((float(np.max(np.abs(action_prob(m,x,cmd)-before))) for x,cmd,before in probes),default=0.)
        append(out/"updates.jsonl",dict(update=u,gradient=grad,weights=dw,physical_probabilities=dp,advantages=advantages,
                                       gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_reserved()))
        if u in (16,32,64):torch.save(m.state_dict(),out/f"rl-{u:02}.pt")
        if pilot and min(dw,dp)>0:break
        if pilot and u==5:write(out/"closed.json",dict(reason="failed pilot"));return
    torch.save(dict(net=m.net.state_dict(),opt=opt.state_dict(),maps=maps.bit_generator.state,choices=choices.bit_generator.state,u=u),out/"resume.pt")


def main():
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("K02p","K02t","K03","K04","K05p","K05t","K06"))
    p.add_argument("--count",type=int,choices=(4,16));a=p.parse_args()
    if a.tag in ("K02p","K02t") and a.count is None:p.error("supply count")
    out=output(a.tag+(f"-{a.count}" if a.count else ""));torch.set_num_threads(1)
    if a.tag in ("K02p","K02t"):fit_stage(out,a.tag=="K02p",a.count)
    if a.tag=="K03":held(out)
    if a.tag=="K04":
        for k in (4,16):evaluate(load_warm(k),out,f"selector-{k}")
    if a.tag in ("K05p","K05t"):train(initial(),out,a.tag=="K05p")
    if a.tag=="K06":
        best=None
        for u in (16,32,64):
            path=RUN/"K05t"/f"rl-{u:02}.pt";m=initial()
            m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"));s=evaluate(m,out,f"rl-{u:02}")
            rank=(s["score"],-s["steps"],-u)
            if best is None or rank>best:
                best=rank;(out/"frozen.pt").write_bytes(path.read_bytes());write(out/"selection.json",dict(update=u,score=s["score"],sha=sha(path)))


if __name__=="__main__":main()
