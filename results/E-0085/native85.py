import argparse
from collections import Counter
import json
from time import perf_counter
from addressed85 import Actor, Model
from common85 import (BANK, DEV, E41, REF, SERVICE_REF, RUN, BlindView, MOVES, Status, admitted, append, env,
                      np, output, read, save, sha, split, torch)

MODES={"joint":0,"independent":1,"single":2}


def build(mode="joint",b=.30,prepared=True):
    torch.manual_seed(85002)
    m=Model()
    m.service.load_state_dict(torch.load(admitted(E41),map_location="cpu",weights_only=True))
    if prepared:
        p=RUN/"AP02t/selected.pt"
        if sha(p)!=json.loads((p.parent/"selected.json").read_bytes())["sha"]:
            raise ValueError("prepared route weights changed")
        m.route.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    m.route.requires_grad_(False)
    m.base_mass.fill_(b)
    m.method.fill_(MODES[mode])
    return m.eval()


def rollout(m,row,noise=None):
    state=env(row)
    actor=Actor(m)
    tape=[]
    decisions=[]
    proposals=0
    with torch.no_grad():
        while state.status is Status.RUNNING:
            x,prior=actor.inputs(BlindView.observe(state.view))
            tx,tp=torch.from_numpy(x),torch.from_numpy(prior)
            device=next(m.physical.parameters()).device
            scores=m(tx.to(device),tp.to(device))
            if noise is not None and np.count_nonzero(prior)>1:
                p=scores.softmax(-1).cpu().numpy().astype(float)
                a=int(noise.choice(8,p=p/p.sum()))
                decisions.append((x,prior,a))
            else:
                a=int(scores.argmax())
            proposals+=int(a!=int(x[:,28].argmax())) if not m.base_only else 0
            state.step(MOVES[a])
            tape.append(str(a))
    actor.inputs.cache_clear()
    actor.source.encode.cache_clear()
    actor.source.old.guard.inputs.cache_clear()
    success=int(state.status is Status.SUCCESS)
    return dict(name=row["name"],family=row["family"],moves="".join(tape),steps=state.steps,status=state.status.name,
                success=success,refuels=state.refuels,repairs=state.repairs,alternative=proposals,
                reward=success-.0005*min(state.steps,200)),decisions


def evaluate(m,out,tag,baseline=False):
    refs={r["name"]:r for r in read(admitted(REF))}
    service_refs={r["name"]:r for r in read(admitted(SERVICE_REF))} if baseline else {}
    stats=Counter()
    stops=Counter()
    fam=Counter()
    wins,losses=[],[]
    changed=0
    for row in read(admitted(DEV)):
        e,_=rollout(m,row)
        append(out/(tag+".jsonl"),e)
        ref=refs[e["name"]]
        if baseline:
            assert all(e[k]==ref[k] for k in ("moves","status","steps","success"))
            assert all(e[k]==service_refs[e["name"]][k] for k in ("moves","status","steps","success","repairs","refuels"))
        changed+=int(e["moves"]!=ref["moves"])
        if e["success"]>ref["success"]:
            wins.append(row["name"])
        if e["success"]<ref["success"]:
            losses.append(row["name"])
        stats.update(success=e["success"],steps=e["steps"],win_steps=e["steps"]*e["success"],
                     alternative=e["alternative"])
        stops[e["status"]]+=1
        fam[e["family"]]+=e["success"]
    result=dict(tag=tag,**stats,stops=stops,families=fam,wins=wins,losses=losses,
                changed_trajectories=changed)
    append(out/"scores.jsonl",result)
    return result


def prepared_dev(out):
    best=None
    for b in (0.,.30,.45):
        m=build(b=b)
        score=evaluate(m,out,f"joint-{int(b*100):02}")
        order=(score["success"],-score["win_steps"],-b)
        if best is None or order>best:
            best=order
    b=-best[2]
    weights={}
    for mode in MODES:
        m=build(mode,b)
        if mode!="joint":
            evaluate(m,out,mode)
        path=out/(mode+".pt")
        torch.save(m.state_dict(),path)
        weights[mode]=sha(path)
    save(out/"selection.json",dict(base_mass=b,weights=weights))


def pre_rl(mode):
    sel=json.loads((RUN/"AP04/selection.json").read_bytes())
    p=RUN/f"AP04/{mode}.pt"
    if sha(p)!=sel["weights"][mode]:
        raise ValueError("warm weights changed")
    m=build(mode,sel["base_mass"])
    m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    return m


def train(tag,mode,out):
    pilot=tag=="AP05p"
    model=pre_rl(mode)
    control=pre_rl(mode)
    model.physical.cuda()
    torch.manual_seed(85006)
    opt=torch.optim.Adam(model.physical.parameters(),lr=.0007)
    maps,noise=np.random.default_rng(85004),np.random.default_rng(85005)
    bank=read(admitted(BANK))
    pool=np.asarray(sum(split()["rl"],[]))
    order=maps.permutation(pool)[:48*16]
    start=1
    if not pilot:
        state=torch.load(RUN/f"AP05p-{mode}/resume.pt",map_location="cuda",weights_only=True)
        model.physical.load_state_dict(state["physical"])
        opt.load_state_dict(state["opt"])
        noise.bit_generator.state=state["noise"]
        start=state["update"]+1
    for u in range(start,5 if pilot else 49):
        begin=perf_counter()
        opt.zero_grad()
        old=[p.detach().clone() for p in model.physical.parameters()]
        check=[]
        for i in order[(u-1)*16:u*16]:
            r=bank[i]
            fixed,_=rollout(control,r)
            actual,data=rollout(model,r,noise)
            advantage=actual["reward"]-fixed["reward"]
            append(out/"episodes.jsonl",dict(update=u,i=int(i),episode=actual,control=fixed,advantage=advantage))
            if not data:
                continue
            x,p,actions=(torch.as_tensor(np.asarray(v),device="cuda") for v in zip(*data))
            lp=model(x,p).log_softmax(-1)
            loss=-advantage/16/len(data)**.5*lp.gather(1,actions[:,None]).sum()
            loss.backward()
            check.append((x[:16],p[:16],lp[:16].detach().exp()))
        grad=float(torch.nn.utils.clip_grad_norm_(model.physical.parameters(),1))
        opt.step()
        with torch.no_grad():
            shift=max(float((p-q).abs().max()) for p,q in zip(model.physical.parameters(),old))
            dp=max((float((model(x,p).softmax(-1)-orig).abs().max()) for x,p,orig in check),default=0.)
        peak=torch.cuda.max_memory_reserved()
        append(out/"updates.jsonl",dict(update=u,grad=grad,weights=shift,physical=dp,peak=peak,
                                       device=torch.cuda.get_device_name(),seconds=perf_counter()-begin))
        if not np.isfinite(grad) or not np.isfinite(dp) or peak>.45*1024**3:
            raise ValueError("invalid physical update")
        if u in (12,24,48):
            torch.save(model.state_dict(),out/f"rl-{u:02}.pt")
        if pilot and min(grad,dp,shift)>0:
            break
        if pilot and u==4:
            save(out/"closed.json",dict(reason="no positive physical pilot in four updates"))
            return
    torch.save(dict(update=u,physical=model.physical.state_dict(),opt=opt.state_dict(),
                    noise=noise.bit_generator.state),out/"resume.pt")


def after(out,mode):
    best=None
    for u in (12,24,48):
        path=RUN/f"AP05t-{mode}/rl-{u:02}.pt"
        model=pre_rl(mode)
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        res=evaluate(model,out,f"rl-{u:02}")
        order=(res["success"],-res["win_steps"],-u)
        if best is None or order>best:
            best=order
            (out/"frozen.pt").write_bytes(path.read_bytes())
            save(out/"selection.json",dict(update=u,success=res["success"],sha=sha(path)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("AP00r","AP04r","AP04","AP05p","AP05t","AP06"))
    parser.add_argument("--mode",choices=("joint","independent"))
    args=parser.parse_args()
    if (args.tag in ("AP05p","AP05t","AP06"))!=bool(args.mode):
        parser.error("specify one registered arm for each physical training or post-RL run")
    torch.set_num_threads(1)
    out=output(args.tag+("-"+args.mode if args.mode else ""))
    try:
        if args.tag=="AP00r":
            m=build(prepared=False)
            m.base_only.fill_(True)
            evaluate(m,out,"before",True)
        elif args.tag=="AP04r":
            evaluate(build(prepared=False),out,"random")
        elif args.tag=="AP04":
            prepared_dev(out)
        elif args.tag=="AP06":
            after(out,args.mode)
        else:
            train(args.tag,args.mode,out)
    except Exception as error:
        save(out/"failure.json",dict(error=repr(error)))
        raise
