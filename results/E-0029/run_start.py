"""Один альтернативный адрес на старте и парный нативный RL."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import multiprocessing
import shutil
import sys
import time
import traceback

from run import (HERE,DATA,BlindView,MOVES,Environment,Status,append,bank,entries,np,save,sha,torch,weights)
from run_outcome import duplicate,native_result,selected
sys.path.insert(0,str(HERE/"start"))
from start.policy_impl import Model, Policy


def load(name,device="cpu"):
    net=Model().to(device)
    net.load_state_dict(torch.load(DATA/name,map_location=device,weights_only=True))
    return net.eval()


def initial():
    torch.manual_seed(29008)
    assert sha(DATA/"outcome-sup.pt")==selected("O05s")["sha256"]
    net=Model()
    net.outcome.load_state_dict(torch.load(DATA/"outcome-sup.pt",map_location="cpu",weights_only=True))
    return net.eval()


def suffix(env,first,continuation):
    a=first
    seq=[]
    while env.status is Status.RUNNING:
        env.step(MOVES[a])
        seq.append(str(a))
        if env.status is Status.RUNNING:
            a=continuation(BlindView.observe(env.view))
    return native_result(env,"".join(seq))


def init_cpu():
    global collector,snapshot
    torch.set_num_threads(1)
    collector=Policy(initial())
    snapshot=None


def begin(case,policy):
    fam,lvl=case
    env=Environment(lvl)
    view=BlindView.observe(env.view)
    assert view.last_move is None
    original,alt,x=policy.proposer.proposal(view)
    @lru_cache(maxsize=384)
    def continuation(v):
        return MOVES.index(policy.continuation(v))
    assert continuation(view)==original[1]
    return dict(name=lvl.title,family=fam),env,original,alt,x,continuation


def collect_map(case):
    row,env,orig,alt,x,resume=begin(case,collector)
    branch=duplicate(env) if alt is not None else None
    factual=suffix(env,orig[1],resume)
    changed=suffix(branch,alt[1],resume) if branch is not None else None
    return dict(**row,original=orig,alternative=alt,x=None if x is None else x.tolist(),
                factual=factual,branch=changed,source="O08d-native")


def collect():
    train=bank("train")
    former=entries(DATA/"O04d-train.jsonl")
    former_names={r["name"] for r in former}
    old_rl={r["name"] for r in entries(DATA/"O02-train.jsonl")}
    diag={r["name"] for r in entries(DATA/"O01d-trips.jsonl") if r["split"]=="diagnostic"}
    fresh=[name for name in train if name not in former_names|old_rl|diag]
    rng=np.random.default_rng(29008)
    order=[fresh[i] for i in rng.permutation(len(fresh))]
    split=dict(fit=[r["name"] for r in former]+order[:1320],cal=order[1320:1620],rl=order[1620:2004])
    assert all(len(split[k])==n for k,n in (("fit",1800),("cal",300),("rl",384)))
    assert len(set.union(*(set(v) for v in split.values())))==2484
    save("O08d-split.json",split)
    save("O08d-split-sha.json",dict(sha256=sha(DATA/"O08d-split.json"),initial_eligible=len(fresh)))
    probe=Policy(initial())
    for r in former:
        p=next((p for p in r["forks"] if p["step"]==0),None)
        _,_,orig,alt,x,_=begin(train[r["name"]],probe)
        assert int(r["moves"][0])==orig[1] and (p is None)==(alt is None)
        if p:
            assert list(orig)==p["original"] and list(alt)==p["alternative"] and np.array_equal(x,p["x"])
        row=dict(name=r["name"],family=r["family"],factual={k:r[k] for k in ("status","success","steps","refuels","repairs","moves")},
                 original=orig,alternative=alt,
                 x=p["x"] if p else None,branch=p["branch"] if p else None,source="O04d-reused",split="fit")
        append("O08d-train.jsonl",row)
    jobs=[train[n] for n in order[:1620]]
    with multiprocessing.get_context("spawn").Pool(4,initializer=init_cpu) as pool:
        for i,row in enumerate(pool.imap(collect_map,jobs)):
            append("O08d-train.jsonl",dict(**row,split="fit" if i<1320 else "cal"))
            if (i+1)%200==0:
                print("O08d",i+1,"new",flush=True)
    rows=entries(DATA/"O08d-train.jsonl")
    assert len({r["name"] for r in rows})==len(rows)==2100
    for group in ("fit","cal"):
        assert {r["name"] for r in rows if r["split"]==group}==set(split[group])
    bs=[r for r in rows if r["branch"] is not None]
    save("O08d-counts.json",dict(rows=len(rows),disputes=len(bs),
         labels={g:dict(Counter(r["branch"]["success"]-r["factual"]["success"] for r in bs if r["split"]==g))
                 for g in ("fit","cal")},data_sha=sha(DATA/"O08d-train.jsonl")))


def evaluate(cases,net,tag,force=False):
    counts,families=Counter(),Counter()
    switches,disputes=0,0
    assert not (DATA/(tag+"-dev.jsonl")).exists()
    for case in cases.values():
        policy=Policy(net)
        row,env,orig,alt,x,resume=begin(case,policy)
        with torch.no_grad():
            score=net(torch.from_numpy(x)).item() if x is not None else None
        use=x is not None and not force and score>net.threshold.item()
        a=alt[1] if use else orig[1]
        # Покартный журнал фиксирует также отсутствие спора.
        result=suffix(env,a,resume)
        append(tag+"-dev.jsonl",dict(**row,**result,original=orig,alternative=alt,score=score,switched=use))
        counts[result["status"]]+=1
        families[row["family"]]+=result["success"]
        switches+=use
        disputes+=x is not None
    res=dict(success=counts["SUCCESS"],statuses=dict(counts),families=dict(families),switches=switches,disputes=disputes)
    save(tag+"-score.json",res)
    if tag in ("O08b","O11p"):
        ref={r["name"]:(r["status"],r["moves"]) for r in entries(DATA/"O00-dev.jsonl")}
        rows=entries(DATA/(tag+"-dev.jsonl"))
        matched=sum(ref[r["name"]]==(r["status"],r["moves"]) for r in rows)
        save(tag+"-match.json",dict(n=len(rows),matched=matched))
        assert len(rows)==matched==100
    print(tag,res,flush=True)
    return res


def fit():
    rng=np.random.default_rng(29009)
    torch.manual_seed(29009)
    assert sha(DATA/"O08d-train.jsonl")==json.loads((DATA/"O08d-counts.json").read_text())["data_sha"]
    rows=entries(DATA/"O08d-train.jsonl")
    fitrows=[r for r in rows if r["split"]=="fit" and r["x"] is not None]
    cal=[r for r in rows if r["split"]=="cal"]
    net=load("start-before.pt","cuda")
    x=torch.tensor([r["x"] for r in fitrows],device="cuda")
    y=torch.tensor([r["branch"]["success"]-r["factual"]["success"] for r in fitrows],device="cuda",dtype=torch.float32)
    with torch.no_grad():
        h=torch.cat([x,net.outcome.gate(x)],-1)
        net.center.copy_(h.mean(0))
        net.scale.copy_(h.std(0,unbiased=False).clamp_min(.05))
    opt=torch.optim.AdamW(net.rank.parameters(),lr=.001,weight_decay=.005)
    for ep in range(1,31):
        order=rng.permutation(len(fitrows))
        for i in range(0,len(order),64):
            ids=torch.as_tensor(order[i:i+64],device="cuda")
            yi=y[ids]
            weight=torch.where(yi==0,.3,1.)
            loss=(weight*(net(x[ids])-yi).square()).sum()/weight.sum()+.03*net.rank.weight.square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.rank.parameters(),1.)
            opt.step()
        with torch.no_grad():
            err=(net(x)-y).square().mean().item()
        append("O09s-loss.jsonl",dict(epoch=ep,mse=err,peak_bytes=torch.cuda.max_memory_allocated()))
        weights(net,"O09s-latest.pt")
    weights(net,"O09s-cal-input.pt")
    cpu=load("O09s-cal-input.pt")
    best=None
    for th in (0.,.1,.2,.35,.55,.8):
        total=sw=0
        for r in cal:
            use=False
            if r["x"] is not None:
                with torch.no_grad():
                    use=cpu(torch.tensor(r["x"])).item()>th
            total+=r["branch" if use else "factual"]["success"]
            sw+=use
        append("O09s-cal.jsonl",dict(threshold=th,success=total,switches=sw,n=len(cal)))
        key=(total,-sw,th)
        if best is None or key>best:
            best=key
            net.threshold.fill_(th)
    weights(net,"start-sup.pt")
    res=evaluate(bank("dev"),load("start-sup.pt"),"O09s")
    save("O09s-selected.json",dict(tag="O09s",score=res["success"],threshold=best[2],
         calibration_score=best[0],sha256=sha(DATA/"start-sup.pt"),switches=res["switches"]))


def online_map(job):
    global collector,snapshot
    case,u,step=job
    if snapshot!=step:
        collector=Policy(load(f"O10-live-{step:02}.pt"))
        snapshot=step
    row,env,orig,alt,x,resume=begin(case,collector)
    prob=None
    use=False
    if x is not None:
        with torch.no_grad():
            raw=collector.net(torch.from_numpy(x)).item()
            prob=float(.2+.6/(1+np.exp(-np.clip((raw-collector.net.threshold.item())/.25,-70.,70.))))
        use=u<prob
    branch=duplicate(env) if use else None
    action=alt[1] if use else orig[1]
    observed=suffix(env,action,resume)
    control=suffix(branch,orig[1],resume) if use else observed.copy()
    return dict(**row,**observed,control=control,original=orig,alternative=alt,probability=prob,
                switched=use,uniform=u,update=step),x


def reinforce():
    rng=np.random.default_rng(29010)
    torch.manual_seed(29010)
    assert sha(DATA/"O08d-split.json")==json.loads((DATA/"O08d-split-sha.json").read_text())["sha256"]
    ids=json.loads((DATA/"O08d-split.json").read_text())["rl"]
    train=bank("train")
    cases=bank("dev")
    net=load("start-sup.pt","cuda")
    opt=torch.optim.Adam(net.rank.parameters(),lr=.001)
    def tensor_sha():
        return hashlib.sha256(b"".join(p.detach().cpu().contiguous().numpy().tobytes() for p in net.rank.parameters())).hexdigest()
    best=-1
    with multiprocessing.get_context("spawn").Pool(4,initializer=init_cpu) as pool:
        for step in range(1,13):
            weights(net,f"O10-live-{step:02}.pt")
            before_sha=tensor_sha()
            jobs=[(train[n],float(rng.random()),step) for n in ids[(step-1)*32:step*32]]
            samples=[]
            for r,x in pool.imap(online_map,jobs):
                append("O10-train.jsonl",r)
                if x is not None:
                    samples.append((x,int(r["switched"]),r["success"]-r["control"]["success"]))
            grad=shift=dp=0.
            if samples:
                x=torch.tensor(np.asarray([s[0] for s in samples]),device="cuda")
                a=torch.tensor([s[1] for s in samples],dtype=torch.bool,device="cuda")
                adv=torch.tensor([s[2] for s in samples],device="cuda")
                prob=.2+.6*((net(x)-net.threshold)/.25).sigmoid()
                old=prob.detach()
                loss=-(adv*torch.where(a,prob.log(),(1-prob).log())).sum()/32.
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.rank.parameters(),1.).item()
                if grad:
                    before=[p.detach().clone() for p in net.rank.parameters()]
                    opt.step()
                    with torch.no_grad():
                        changed=.2+.6*((net(x)-net.threshold)/.25).sigmoid()
                        dp=(changed-old).abs().max().item()
                        shift=sum((p-b).square().sum() for p,b in zip(net.rank.parameters(),before)).sqrt().item()
                    assert shift>0 and dp>0 and x.is_cuda
            tag=f"O10-u{step:02}"
            weights(net,tag+".pt")
            append("O10-updates.jsonl",dict(update=step,disputes=len(samples),nonzero=sum(s[2]!=0 for s in samples),
                   norm=grad,device=str(net.rank.weight.device),weight_l2=shift,probability_delta=dp,
                   sha_before=before_sha,sha_after=tensor_sha(),
                   peak_bytes=torch.cuda.max_memory_allocated()))
            print(tag,grad,flush=True)
            if step in (4,8,12):
                res=evaluate(cases,load(tag+".pt"),tag)
                if res["success"]>best:
                    best=res["success"]
                    shutil.copyfile(DATA/(tag+".pt"),DATA/"start-frozen.pt")
                    save("O10-selected.json",dict(tag=tag,score=best,threshold=net.threshold.item(),
                         sha256=sha(DATA/"start-frozen.pt"),switches=res["switches"]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("O08b","O08d","O09s","O10","O11p"))
    parser.add_argument("--review",required=True)
    args=parser.parse_args()
    stage=args.stage
    review=(HERE/"evaluation"/args.review).resolve()
    assert review.parent==HERE/"evaluation" and review.is_file()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    files=[HERE/"run_start.py",*(HERE/"start").glob("*.py")]
    with (DATA/(stage+"-started.json")).open("x",encoding="utf-8") as f:
        json.dump(dict(start=time.time(),code={p.name:sha(p) for p in files},review=sha(review)),f)
    try:
        if stage in ("O09s","O10"):
            torch.cuda.set_per_process_memory_fraction(min(1.,.8*1024**3/torch.cuda.get_device_properties(0).total_memory))
        if stage=="O08b":
            net=initial()
            weights(net,"start-before.pt")
            evaluate(bank("dev"),net,stage)
        elif stage=="O08d":
            collect()
        elif stage=="O09s":
            fit()
        elif stage=="O10":
            reinforce()
        else:
            evaluate(bank("dev"),load("start-frozen.pt"),stage,force=True)
        save(stage+"-complete.json",dict(end=time.time()))
    except BaseException:
        save(stage+"-failed.json",dict(end=time.time(),traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
