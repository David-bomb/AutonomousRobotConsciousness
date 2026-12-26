"""Registered E27 phases. Only two fixed input banks can be opened as scenes."""
import argparse
import hashlib
import json
import random
import traceback
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy_impl import HERE,ROOT,Head,Policy,BlindView,MOVES,H11
from maze.environment import Environment,Status
from maze.levels import Level
from policy import edges
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

RUN=HERE/"runs"
TRAIN=ROOT/"results/E-0020/train-extra/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
REF=H11.with_suffix(".jsonl")
J=ROOT/"results/E-0020/vision/runs/J01t"
CHECKS={TRAIN:"def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea",
        DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"}
PATCH=("chambers","islands")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def lines(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8-sig").splitlines()]

def bank(p):
    assert digest(p)==CHECKS[p]
    return lines(p)

def level(c):
    return Level.parse("\n".join([c["name"],f'{c["fuel"]} {c["health"]}',*c["grid"]]))

def new_head(path=None):
    torch.set_num_threads(1)
    torch.manual_seed(27002)
    head=Head()
    if path:
        head.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return head

def episode(task):
    c,path,ablate,seed=task
    policy=Policy(new_head(path),ablate)
    env=Environment(level(c));rng=np.random.default_rng(seed)
    rewards=[];actions=[];orig=[];admitted=[];feats=[];choices=[];steps=[];logp=[]
    last_memory=None;position_set=set();repeats=0;mask_errors=0
    while env.status is Status.RUNNING:
        view=BlindView.observe(env.view);old,data=policy.inputs(view)
        if view.memory!=last_memory:
            last_memory=view.memory;position_set.clear()
        repeats+=view.position in position_set;position_set.add(view.position)
        if data is not None and seed is not None and data[2].sum()>1:
            with torch.no_grad():
                logits=policy.head(*(torch.from_numpy(a) for a in data[:3]))
                lp=logits.log_softmax(-1).numpy()
                probs=np.exp(lp.astype(np.float64));probs/=probs.sum()
            a=int(rng.choice(8,p=probs))
            steps.append(env.steps);feats.append(data[:3]);choices.append(a);logp.append(float(lp[a]))
        else:
            a=policy.decision(view)
        if data is not None:mask_errors+=int(not data[2][a])
        actions.append(str(a));orig.append(str(old));admitted.append(str(int(data is not None)))
        f,r=env.refuels,env.repairs
        before=max(abs(view.dx),abs(view.dy))
        env.step(MOVES[a])
        after=max(abs(env.view.dx),abs(env.view.dy))
        terminal=0 if env.status is Status.RUNNING else (4 if env.status is Status.SUCCESS else -1)
        rewards.append(-.003+.015*(before-after)+.25*((f==0 and env.refuels>0)+(r==0 and env.repairs>0))+terminal)
    record=dict(name=c["name"],family=c["family"],status=env.status.name,success=int(env.status is Status.SUCCESS),
                steps=env.steps,moves="".join(actions),h11="".join(orig),gate="".join(admitted),
                refuels=env.refuels,repairs=env.repairs,stale_revisits=repeats,illegal=mask_errors)
    if seed is None:return record
    record.update(seed=seed,reward=sum(rewards),learn_steps=len(steps))
    ret=0.;returns=np.zeros(len(rewards),np.float32)
    for i in reversed(range(len(rewards))):
        ret=rewards[i]+.99*ret;returns[i]=ret
    data=None
    if feats:
        data=tuple(np.stack(col) for col in zip(*feats))+(np.array(choices),np.array(logp,np.float32),returns[steps])
    return record,data

def codes():
    deps=[HERE/"rooms.cpp",HERE/"rooms.dll",HERE/"policy_impl.py",HERE/"run_rooms.py",HERE/"protocol.md",
          ROOT/"results/E-0020/posterior/worlds.cpp",ROOT/"results/E-0021/conditional/route_base.py",
          ROOT/"results/E-0021/gating/policy_impl.py",H11,
          ROOT/"results/E-0021/barriers/policy_impl.py",ROOT/"results/E-0021/barriers/structures.py",
          ROOT/"results/E-0020/itinerary/policy_impl.py",ROOT/"results/E-0018/policy.py",
          *(ROOT/"maze"/(n+".py") for n in ("environment","memory","grid","interface","levels"))]
    return {str(p.relative_to(ROOT)).replace("\\","/"):digest(p) for p in deps}

def evaluate(out,path,ablate,pool):
    tasks=[(c,str(path),ablate,None) for c in bank(DEV)]
    rows=[]
    with (out/"dev.jsonl").open("x",encoding="utf-8") as f:
        for record in pool.map(episode,tasks):
            f.write(json.dumps(record)+"\n");f.flush();rows.append(record)
    by={}
    for fam in sorted({r["family"] for r in rows}):
        rr=[r for r in rows if r["family"]==fam]
        by[fam]=dict(wins=sum(r["success"] for r in rr),admitted_steps=sum(r["gate"].count("1") for r in rr),
                     switched_steps=sum(sum(a!=b for a,b in zip(r["moves"],r["h11"])) for r in rr),
                     switched_maps=sum(r["moves"]!=r["h11"] for r in rr),
                     admitted_maps=sum("1" in r["gate"] for r in rr),revisits=sum(r["stale_revisits"] for r in rr))
    result=dict(success=sum(r["success"] for r in rows),families=by,weights=digest(path),
               illegal=sum(r["illegal"] for r in rows))
    save(out/"summary.json",result);print(out.name,result["success"],flush=True)
    return rows

def label(task):
    c,tr=task
    env=Environment(level(c));policy=Policy(new_head());grid=env.level.grid
    h=len(grid);w=len(grid[0])
    rows=np.frombuffer("".join(grid).encode("ascii"),np.uint8)
    s,e,l,r=edges(h,w);ok=(rows[np.stack((s,e,l,r))]!=ord("#")).all(0)
    graph=csr_matrix((np.ones(ok.sum(),np.uint8),(s[ok],e[ok])),shape=(w*h,w*h))
    wanted=set(np.linspace(0,len(tr["moves"])-1,min(24,len(tr["moves"])),dtype=int))
    cache={};found=[]
    for i,ch in enumerate(tr["moves"]):
        view=BlindView.observe(env.view)
        if i in wanted:
            old,data=policy.inputs(view)
            if data is not None:
                x,b,mask,t,kind=data
                if t not in cache:cache[t]=dijkstra(graph,indices=t,unweighted=True)
                pos=view.position[1]*w+view.position[0];dst=cache[t];y=np.zeros(8,bool)
                for a,m in enumerate(MOVES):
                    dx,dy=m.value
                    if "#" not in (view.window[1+dy][1+dx],view.window[1][1+dx],view.window[1+dy][1]):
                        y[a]=dst[pos+dx+dy*w]==dst[pos]-1
                found.append((x,b,mask,y,old,t,kind,i))
        env.step(MOVES[int(ch)])
    assert env.status.name==tr["status"] and env.steps==tr["steps"]
    return c["name"],len(wanted),found

def q01(out,pool):
    source={c["name"]:c for c in bank(TRAIN)}
    paths=sorted(J.glob("shard-*.json"));assert len(paths)==50
    hash_bytes=b"".join(bytes.fromhex(digest(p)) for p in paths)
    assert hashlib.sha256(hash_bytes).hexdigest()=="fef6f091899a50a4fc49564afeaf6ce868e0c053d59d4bc41a0a9a0e5fc431a3"
    traces={t["name"]:t for p in paths for t in read(p) if t["family"] in PATCH}
    assert len(traces)==200 and all(t["family"]==source[n]["family"] for n,t in traces.items())
    rank=lambda n:hashlib.sha256(("27001:"+n).encode()).hexdigest()
    hold=sorted(n for fam in PATCH for n in sorted([n for n in traces if source[n]["family"]==fam],key=rank)[:10])
    fit=sorted(set(traces)-set(hold))
    save(out/"split.json",dict(hold=hold,fit=fit,shards={p.name:digest(p) for p in paths}))
    for subset,names in (("hold",hold),("fit",fit)):
        blocks=[];ids=[];maps=[]
        for n,nwant,records in pool.map(label,[(source[n],traces[n]) for n in names]):
            maps.append(dict(name=n,requested=nwant,admitted=len(records)))
            ids.extend([n]*len(records));blocks.extend(records)
        cols=[np.stack(col) for col in zip(*blocks)]
        arrays=dict(zip(("x","b","m","y","old","target","kind","step"),cols))
        np.savez_compressed(out/(subset+".npz"),**arrays,case=np.array(ids))
        save(out/(subset+"-maps.json"),maps)
        print(subset,len(blocks),flush=True)

def gpu():
    torch.set_num_threads(1);torch.manual_seed(27002)
    torch.cuda.set_per_process_memory_fraction(min(1.,.7*2**30/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()

def tensors(path):
    with np.load(path) as a:
        return [torch.from_numpy(a[k]).cuda() for k in ("x","b","m","y","old")]

def metrics(head,data):
    x,b,m,y,old=data
    with torch.no_grad():
        logits=head(x,b,m);a=logits.argmax(-1);ids=torch.arange(len(a),device=a.device)
        ok=(m&y).any(-1)
        good=logits.masked_fill(~y,-1e9).logsumexp(-1)
        loss=logits.logsumexp(-1)-good
        return dict(n=len(a),reachable=int(ok.sum()),correct=int(y[ids,a].sum()),base=int(y[ids,old].sum()),
                    nll=float(loss[ok].mean()),correct_before_mask=int(y.sum()),correct_after_mask=int((y&m).sum()))

def audit(head,saved,oldprob,panel):
    with torch.no_grad():
        newprob=head(*panel).softmax(-1)
    result=dict(weight_delta=max(float((p.detach()-v).abs().max()) for p,v in zip(head.parameters(),saved)),
        probability_delta=float((newprob-oldprob).abs().max()),changed=int((newprob.argmax(-1)!=oldprob.argmax(-1)).sum()),
        panel=len(oldprob),peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        gpu=torch.cuda.get_device_name(0))
    return result

def teacher(out,part2):
    gpu()
    train=tensors(RUN/"Q01/fit.npz");hold=tensors(RUN/"Q01/hold.npz")
    x,b,m,y,old=train
    fit=torch.where((m&y).any(-1))[0]
    net=new_head().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001)
    rng=torch.Generator().manual_seed(27002)
    if part2:
        chk=torch.load(RUN/"Q02P/state.pt",weights_only=True)
        net.load_state_dict(chk["net"]);opt.load_state_dict(chk["opt"])
    results=[]
    for epoch in range(1,9):
        order=fit[torch.randperm(len(fit),generator=rng)]
        for j,ix in enumerate(order.split(128)):
            if part2 and (epoch,j)==(1,0):continue
            if not part2:
                params=[p.detach().clone() for p in net.parameters()]
                panel=tuple(a[ix] for a in train[:3]);before=net(*panel).detach().softmax(-1)
            logits=net(x[ix],b[ix],m[ix]);good=logits.masked_fill(~y[ix],-1e9)
            loss=(logits.logsumexp(-1)-good.logsumexp(-1)).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
            if not part2:
                evidence=audit(net,params,before,panel);save(out/"delta.json",evidence)
                assert evidence["weight_delta"]>0 and evidence["probability_delta"]>0 and evidence["peak_reserved"]<=.7*2**30
                torch.save(dict(net=net.state_dict(),opt=opt.state_dict()),out/"state.pt")
                print(evidence,flush=True);return
        if epoch in (2,4,8):
            row=dict(epoch=epoch,**metrics(net,hold))
            results.append(row);torch.save(net.cpu().state_dict(),out/f"e{epoch}.pt");net.cuda()
    best=max(results,key=lambda r:(r["correct"],-r["nll"],-r["epoch"]))
    save(out/"metrics.json",results);save(out/"selected.json",best)
    print(best,flush=True)

def teacher_path():
    return RUN/"Q02T"/f"e{read(RUN/'Q02T/selected.json')['epoch']}.pt"

def schedule():
    hold=set(read(RUN/"Q01/split.json")["hold"])
    rng=random.Random(27004);by={}
    for c in bank(TRAIN):
        if c["name"] not in hold:by.setdefault(c["family"],[]).append(c)
    for v in by.values():rng.shuffle(v)
    others=sorted(set(by)-set(PATCH))
    return [[(by[f].pop(),rng.randrange(2**32)) for f in [*PATCH*4,*rng.sample(others,2)]] for _ in range(12)]

def rl(out,part2,pool):
    gpu();net=new_head(teacher_path()).cuda();opt=torch.optim.Adam(net.parameters(),lr=.001)
    rng=torch.Generator().manual_seed(27004)
    if part2:
        state=torch.load(RUN/"Q04P/state.pt",weights_only=True)
        net.load_state_dict(state["net"]);opt.load_state_dict(state["opt"]);rng.set_state(state["rng"].cpu())
    for i,group in enumerate(schedule(),1):
        if (part2 and i==1) or (not part2 and i>1):continue
        start=out/f"before-{i:02}.pt";torch.save({k:v.cpu() for k,v in net.state_dict().items()},start)
        rec=list(pool.map(episode,[(c,str(start),False,s) for c,s in group]))
        save(out/f"episodes-{i:02}.json",[r for r,d in rec])
        pieces=[d for r,d in rec if d is not None]
        x,b,m,a,old,returns=[torch.from_numpy(np.concatenate(z)).cuda() for z in zip(*pieces)]
        adv=(returns-returns.mean())/(returns.std(unbiased=False)+1e-8)
        params=[p.detach().clone() for p in net.parameters()]
        panel=(x,b,m);before=net(*panel).detach().softmax(-1)
        for ep in range(3):
            for ix in torch.randperm(len(a),generator=rng).split(256):
                lp=net(x[ix],b[ix],m[ix]).log_softmax(-1).gather(1,a[ix,None]).squeeze(1)
                ratio=(lp-old[ix]).exp()
                loss=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
        evidence=audit(net,params,before,panel);save(out/f"delta-{i:02}.json",evidence)
        assert evidence["peak_reserved"]<=.7*2**30
        print(i,evidence,flush=True)
        if i==1:
            assert evidence["weight_delta"]>0 and evidence["probability_delta"]>0
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.get_state()),out/"state.pt")
        if i in (6,12):
            torch.save({k:v.cpu() for k,v in net.state_dict().items()},out/f"u{i}.pt")

def selected():
    return RUN/"Q04T"/f"u{read(RUN/'Q05/selected.json')['packet']}.pt"

def execute(stage,out,pool):
    save(out/"inputs.json",codes())
    if stage=="Q00":
        path=out/"initial.pt";torch.save(new_head().state_dict(),path)
        rr=evaluate(out,path,False,pool)
        ref={r["name"]:r for r in lines(REF)}
        mismatches=[r["name"] for r in rr if any(r[k]!=ref[r["name"]][k] for k in ("moves","status","steps","success"))]
        save(out/"exact.json",dict(mismatches=mismatches,n=len(ref),reference_sha=digest(REF)))
        assert len(ref)==len(rr)==100 and not mismatches
    elif stage=="Q01":q01(out,pool)
    elif stage in ("Q02P","Q02T"):teacher(out,stage.endswith("T"))
    elif stage=="Q03":evaluate(out,teacher_path(),False,pool)
    elif stage in ("Q04P","Q04T"):rl(out,stage.endswith("T"),pool)
    elif stage=="Q05":
        scores=[]
        for i in (6,12):
            dest=out/f"u{i}";dest.mkdir()
            rows=evaluate(dest,RUN/"Q04T"/f"u{i}.pt",False,pool)
            scores.append(dict(packet=i,score=sum(r["success"] for r in rows)))
        save(out/"selected.json",max(scores,key=lambda r:(r["score"],-r["packet"])))
    elif stage=="Q06":evaluate(out,selected(),True,pool)
    else:raise ValueError(stage)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices="Q00 Q01 Q02P Q02T Q03 Q04P Q04T Q05 Q06".split())
    cli.add_argument("--id",default=None)
    cli.add_argument("--workers",type=int,default=3)
    args=cli.parse_args();out=RUN/(args.id or args.stage);out.mkdir(parents=True,exist_ok=False)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            execute(args.stage,out,pool)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
