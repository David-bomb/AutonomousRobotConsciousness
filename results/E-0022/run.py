"""Paired physical rollouts on T00, separated from the frozen observation-only policy."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"results/E-0018")]
from maze.environment import Environment, Status
from maze.grid import wave
from maze.levels import Level
from policy import MOVES, BlindView
from policy_impl import Encoder, Network, Policy
from route_base import RouteEncoder
from service_base import encode as service_features
import numpy as np
import torch


FILES={"train":(HERE.parent/"E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
       "dev":(ROOT/"results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
BASE=HERE.parent/"E-0020/itinerary/runs/I02/frozen.pt"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")


def append(path,obj):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(obj,ensure_ascii=False)+"\n")


def bank(split):
    path,digest=FILES[split]
    if sha(path)!=digest:
        raise ValueError(f"{split} hash mismatch")
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def level_for(row):
    return Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}',*row["grid"]]))


def initial():
    if sha(BASE)!="2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695":
        raise ValueError("base weights mismatch")
    torch.manual_seed(20603)
    net=Network()
    net.base.load_state_dict(torch.load(BASE,map_location="cpu",weights_only=True))
    return net.eval()


def evaluate(cases,net,out,tag):
    counts=Counter()
    families=Counter()
    steps=0
    for row in cases:
        env=Environment(level_for(row))
        agent=Policy(net)
        decide=lru_cache(maxsize=384)(agent)
        moves=[]
        while env.status is Status.RUNNING:
            action=decide(BlindView.observe(env.view))
            moves.append(str(MOVES.index(action)))
            env.step(action)
        success=int(env.status is Status.SUCCESS)
        counts[env.status.name]+=1
        families[row["family"]]+=success
        steps+=env.steps*success
        append(out/(tag+".jsonl"),dict(name=row["name"],family=row["family"],status=env.status.name,
            steps=env.steps,success=success,moves="".join(moves)))
    result=dict(tag=tag,success=counts["SUCCESS"],families=families,successful_steps=steps,reasons=counts)
    append(out/"scores.jsonl",result)
    print(result,flush=True)
    return result


def collect(job):
    out,index,row,seed=job
    torch.set_num_threads(1)
    net=initial()
    level=level_for(row)
    env=Environment(level)
    baseline=index%2
    route=RouteEncoder()
    @lru_cache(maxsize=2048)
    def first(view):
        x,p=route.encode(view)
        with torch.no_grad():
            return int(net.base(torch.from_numpy(x),torch.from_numpy(p)).argmax())
    @lru_cache(maxsize=2048)
    def second(view):
        return int(service_features(view)[1].argmax())
    agents=(first,second)
    rng=np.random.default_rng(seed)
    prefix=[]
    candidates=[]
    seen=set()
    while env.status is Status.RUNNING:
        view=BlindView.observe(env.view)
        a=agents[baseline](view)
        if env.steps<240 and view not in seen:
            seen.add(view)
            legal=[i for i,m in enumerate(MOVES) if "#" not in
                   (view.window[1+m.value[1]][1+m.value[0]],view.window[1][1+m.value[0]],view.window[1+m.value[1]][1])]
            if len(legal)>=2:
                disagreement=a!=agents[1-baseline](view)
                priority=rng.random()**(1/(6 if disagreement else 1))
                candidates.append((env.steps,priority,legal))
        prefix.append(str(a))
        env.step(MOVES[a])
    candidates=sorted(candidates,key=lambda z:-z[1])
    chosen=[]
    for item in candidates:
        if all(abs(prev[0]-item[0])>=3 for prev in chosen):
            chosen.append(item)
            if len(chosen)==4:
                break
    distances={p:d for p,d,_ in wave(level.grid,[level.goal])}
    stem=f"case-{index:04}"
    result=dict(name=row["name"],family=row["family"],rollin=baseline,seed=seed,
                rollin_moves="".join(prefix),rollin_status=env.status.name,states=[])
    arrays={k:[] for k in ("route","prior","service","other","returns","valid")}
    encoder=Encoder()
    replay=Environment(level)
    for step,_,legal in sorted(chosen):
        while replay.steps<step:
            replay.step(MOVES[int(prefix[replay.steps])])
        view=BlindView.observe(replay.view)
        start_d=distances[replay.position]
        rows=[]
        targets=np.zeros(8,np.float32)
        mask=np.zeros(8,bool)
        for a in legal:
            mask[a]=True
            for cont,decide in enumerate(agents):
                branch=deepcopy(replay)
                if branch.view!=replay.view or branch.steps!=step or branch._memory is replay._memory:
                    raise RuntimeError("native branch state mismatch")
                moves=[str(a)]
                branch.step(MOVES[a])
                while branch.status is Status.RUNNING:
                    move=decide(BlindView.observe(branch.view))
                    moves.append(str(move))
                    branch.step(MOVES[move])
                progress=np.clip((start_d-distances[branch.position])/max(1,start_d),-1,1)
                services=int(replay.refuels==0 and branch.refuels>0)+int(replay.repairs==0 and branch.repairs>0)
                reward=float(int(branch.status is Status.SUCCESS)+.15*progress+.02*services-.001*min(len(moves),150))
                targets[a]+=reward/2
                rows.append(dict(action=a,continuation=cont,status=branch.status.name,
                                 reward=reward,moves="".join(moves),remaining_steps=len(moves)))
        result["states"].append(dict(step=step,branches=rows))
        for key,value in zip(arrays,(*encoder.encode(view),targets,mask),strict=True):
            arrays[key].append(value)
    save(out/(stem+".json"),result)
    if chosen:
        np.savez_compressed(out/(stem+".npz"),**{k:np.stack(v) for k,v in arrays.items()})
    return len(chosen)


def fit(out,sources,epochs,checkpoints):
    names=("route","prior","service","other","returns","valid")
    arrays={k:[] for k in names}
    for source in sources:
        for path in sorted(source.glob("case-*.npz")):
            with np.load(path) as data:
                for k in names:
                    arrays[k].append(data[k])
    tensor=[torch.from_numpy(np.concatenate(arrays[k])).cuda() for k in names]
    rows=len(tensor[0])
    if rows<1:
        raise ValueError("no branching states")
    raw=tensor[-2]
    mask=tensor[-1]
    target=raw-((raw*mask).sum(-1)/mask.sum(-1))[:,None]
    net=initial().cuda().train()
    opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.001)
    rng=np.random.default_rng(20603)
    old={k:p.detach().clone() for k,p in net.named_parameters() if p.requires_grad}
    for epoch in range(1,epochs+1):
        for idx in np.array_split(rng.permutation(rows),max(1,(rows+63)//64)):
            features=[v[idx] for v in tensor[:4]]
            _,values=net(*features)
            active=mask[idx]
            loss=torch.nn.functional.smooth_l1_loss(values[active],target[idx][active],beta=.15)
            opt.zero_grad()
            loss.backward()
            norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.))
            with torch.no_grad():
                before=net(*features)[0]
            opt.step()
            if epoch==1 and not (out/"gpu.json").exists():
                with torch.no_grad():
                    after=net(*features)[0]
                    change={k:float((p-old[k]).abs().max()) for k,p in net.named_parameters() if k in old}
                    report=dict(gpu=torch.cuda.get_device_name(),device=str(next(net.parameters()).device),
                       weights=change,grad=norm,logits=float((after-before).abs().max()),
                       flipped=int((before.argmax(-1)!=after.argmax(-1)).sum()),
                       peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
                save(out/"gpu.json",report)
                if max(change.values())<=0 or report["logits"]<=0:
                    raise RuntimeError("no real GPU update")
        append(out/"loss.jsonl",dict(epoch=epoch,last_loss=float(loss.detach()),states=rows))
        if epoch in checkpoints:
            torch.save(net.state_dict(),out/f"epoch-{epoch:02}.pt")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",choices=("Q00","Q01p","Q01","Q02"))
    args=parser.parse_args()
    out=HERE/"runs"/args.run
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    save(out/"inputs.json",dict(start=time.time(),run=args.run,inputs={k:h for k,(_,h) in FILES.items()},
         sha256={p.name:sha(p) for p in (Path(__file__),HERE/"policy_impl.py",HERE/"route_base.py",HERE/"service_base.py",BASE)}))
    if args.run=="Q00":
        net=initial()
        torch.save(net.state_dict(),out/"initial.pt")
        evaluate(bank("dev"),net,out,"initial")
        return
    if args.run=="Q02":
        best=None
        for epoch in (6,12,24):
            net=Network()
            path=HERE/"runs/Q01"/f"epoch-{epoch:02}.pt"
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            score=evaluate(bank("dev"),net.eval(),out,f"epoch-{epoch:02}")
            rank=(score["success"],-score["successful_steps"])
            if best is None or rank>best:
                best=rank
                (out/"frozen.pt").write_bytes(path.read_bytes())
        return
    pilot=args.run=="Q01p"
    excludes=set() if pilot else set(json.loads((HERE/"runs/Q01p/sample.json").read_text()))
    if not pilot:
        proof=json.loads((HERE/"runs/Q01p/gpu.json").read_text())
        if proof["logits"]<=0:
            raise RuntimeError("pilot gate")
    rng=np.random.default_rng(20601 if pilot else 20602)
    rows=[r for r in bank("train") if r["name"] not in excludes]
    sample=[]
    for fam in sorted({r["family"] for r in rows}):
        group=[r for r in rows if r["family"]==fam]
        sample.extend(group[i] for i in rng.choice(len(group),1 if pilot else 24,replace=False))
    rng.shuffle(sample)
    save(out/"sample.json",[row["name"] for row in sample])
    jobs=[(out,i,row,int(rng.integers(2**32))) for i,row in enumerate(sample)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        n=sum(pool.map(collect,jobs))
    save(out/"collected.json",dict(maps=len(sample),states=n))
    fit(out,[out] if pilot else [HERE/"runs/Q01p",out],1 if pilot else 24,{1} if pilot else {6,12,24})


if __name__=="__main__":
    main()
