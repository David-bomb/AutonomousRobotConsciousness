"""L00 through L03. The true graph is confined to the T00 teaching branch."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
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
from maze.grid import destination, locations, wave
from maze.levels import Level
from policy import MOVES, BlindView
from policy_impl import Encoder, Network, Policy
import numpy as np
import torch


FILES={"train":(HERE.parent/"E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
       "dev":(ROOT/"results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
BASE=HERE.parent/"E-0020/itinerary/runs/I02/frozen.pt"
TRACES=HERE.parent/"E-0020/vision/runs/J01t"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")


def append(path,obj):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(obj,ensure_ascii=False)+"\n")


def bank(split):
    p,expected=FILES[split]
    if sha(p)!=expected: raise ValueError("unapproved bank")
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()]


def parse(row):
    return Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))


def initial():
    if sha(BASE)!="2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695":
        raise ValueError("unapproved base")
    torch.manual_seed(20701)
    net=Network()
    net.base.load_state_dict(torch.load(BASE,weights_only=True,map_location="cpu"))
    return net


def episode(row,net,*,ignore=False,rng=None):
    env=Environment(parse(row))
    enc=Encoder(net,ignore_readings=ignore)
    device=next(net.parameters()).device
    seq,items=[],[]
    active_count=0
    while env.status is Status.RUNNING:
        args=enc.encode(BlindView.observe(env.view))
        with torch.no_grad():
            logit,confidence,_=net(*[torch.as_tensor(a,device=device) for a in args])
            active=float(confidence.sigmoid())>=.68
            active_count+=int(active)
            if active and rng is not None:
                probs=(logit/.7).softmax(-1).cpu().numpy().astype(float)
                action=int(rng.choice(8,p=probs/probs.sum()))
                items.append((*args,action))
            else:
                action=int(logit.argmax())
        seq.append(str(action))
        env.step(MOVES[action])
    return dict(name=row["name"],family=row["family"],status=env.status.name,
       success=int(env.status is Status.SUCCESS),steps=env.steps,active=active_count,moves="".join(seq)),items


def evaluate(cases,net,out,tag,*,ignore=False):
    rows=[]
    for row in cases:
        result,_=episode(row,net,ignore=ignore)
        append(out/(tag+".jsonl"),result)
        rows.append(result)
    result=dict(tag=tag,success=sum(r["success"] for r in rows),
        families={f:sum(r["success"] for r in rows if r["family"]==f) for f in sorted({r["family"] for r in rows})},
        active_maps={f:sum(r["active"]>0 for r in rows if r["family"]==f) for f in sorted({r["family"] for r in rows})},
        statuses=dict(Counter(r["status"] for r in rows)))
    append(out/"scores.jsonl",result)
    print(result,flush=True)
    return result["success"],result["families"]["terraces"]


def teach_case(job):
    out,index,row,trip=job
    torch.set_num_threads(1)
    net=initial()
    enc=Encoder(net)
    level=parse(row)
    env=Environment(level)
    f,r=[locations(level.grid,s) for s in "FR"]
    sites=[level.goal,*f,*r]
    kind=np.repeat([0,1,2],[1,len(f),len(r)])
    w=len(level.grid[0])
    field=np.full((len(sites),w*len(level.grid)),1e4)
    for i,site in enumerate(sites):
        for (x,y),d,_ in wave(level.grid,[site]):
            field[i,y*w+x]=d
    ids=np.array([p[1]*w+p[0] for p in sites])
    first,second=np.array([(0,0)]+[(i,0) for i in range(1,len(sites))]+[
        (i,j) for i in range(1,len(sites)) for j in range(1,len(sites)) if kind[i]!=kind[j]]).T
    tail=field[first,ids[second]]
    last=field[second,ids[0]]
    data={key:[] for key in ("gate","slopes","base","road_target","direction","all_directions")}
    for command in trip["moves"]:
        if env.steps%4==0 and env.steps<160:
            args=enc.encode(BlindView.observe(env.view))
            pos=env.position[1]*w+env.position[0]
            neigh=[destination(level.grid,env.position,a) for a in MOVES]
            valid=np.array([v is not None for v in neigh])
            dst=np.array([p[1]*w+p[0] if p is not None else pos for p in neigh])
            length=field[first[:,None],dst]+1
            total=length+tail[:,None]+last[:,None]
            cost=total.copy()
            for k,needed in ((1,len(f) and not env.refuels),(2,len(r) and not env.repairs)):
                if needed:
                    cost+=1.65*np.where((kind[first]==k)[:,None],length,
                        np.where((kind[second]==k)[:,None],length+tail[:,None],total))
            cost[ids[first]==pos]=1e6
            value=cost.min(axis=0)
            value[dst==ids[0]]=0.
            value[~valid]=1e6
            direction=(value<=value.min()+1e-4).astype(np.float32)
            direction/=direction.sum()
            all_directions=valid & (field[:,dst]==field[:,pos,None]-1)
            for key,v in zip(data,(*args,int(row["family"]=="terraces"),direction,all_directions),strict=True):
                data[key].append(v)
        env.step(MOVES[int(command)])
    if env.status.name!=trip["status"] or env.steps!=trip["steps"]:
        raise ValueError("trace replay mismatch")
    np.savez_compressed(out/f"case-{index:04}.npz",**{k:np.stack(v) for k,v in data.items()})
    return len(data["gate"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",choices=("L00","L01t","L01s","L02","L03"))
    args=parser.parse_args()
    out=HERE/"runs"/args.run
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    meta=dict(run=args.run,start=time.time(),banks={k:v[1] for k,v in FILES.items()},
        hashes={p.name:sha(p) for p in [Path(__file__),HERE/"policy_impl.py",HERE/"route_base.py",
        HERE/"corridors.cpp",HERE/"corridors.dll",BASE]})
    save(out/"inputs.json",meta)
    net=initial()
    if args.run=="L00":
        torch.save(net.state_dict(),out/"initial.pt")
        evaluate(bank("dev"),net.eval(),out,"initial")
        return
    if args.run=="L01t":
        cases={r["name"]:r for r in bank("train")}
        shards=sorted(TRACES.glob("shard-*.json"))
        digest=hashlib.sha256(b"".join(bytes.fromhex(sha(p)) for p in shards)).hexdigest()
        if digest!="fef6f091899a50a4fc49564afeaf6ce868e0c053d59d4bc41a0a9a0e5fc431a3":
            raise ValueError("trace hash mismatch")
        trips=[r for p in shards for r in json.loads(p.read_bytes())]
        save(out/"order.json",[(r["name"],r["family"]) for r in trips])
        with ProcessPoolExecutor(max_workers=4) as pool:
            n=sum(pool.map(teach_case,[(out,i,cases[t["name"]],t) for i,t in enumerate(trips)]))
        save(out/"ready.json",dict(maps=len(trips),rows=n,trace_sha256=digest))
        return
    if args.run=="L03":
        net.load_state_dict(torch.load(HERE/"runs/L02/frozen.pt",map_location="cpu",weights_only=True))
        evaluate(bank("dev"),net.eval(),out,"no-sensor",ignore=True)
        return
    dev=bank("dev")
    if args.run=="L01s":
        if not (HERE/"runs/L01t/ready.json").is_file(): raise ValueError("missing labels")
        values={k:[] for k in ("gate","slopes","base","road_target","direction")}
        for p in sorted((HERE/"runs/L01t").glob("case-*.npz")):
            with np.load(p) as data:
                for k in values: values[k].append(data[k])
        gate,slopes,base,road,direction=[torch.from_numpy(np.concatenate(a)).float().cuda() for a in values.values()]
        net.cuda()
        opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.002)
        rng=np.random.default_rng(20701)
        best=None
        for epoch in range(1,21):
            for idx in np.array_split(rng.permutation(len(road)),max(1,(len(road)+127)//128)):
                _,confidence,logit=net(gate[idx],slopes[idx],base[idx])
                loss=torch.nn.functional.binary_cross_entropy_with_logits(confidence,road[idx],pos_weight=torch.tensor(2.,device="cuda"))
                active=road[idx]>0
                if active.any():
                    loss=loss-(direction[idx][active]*logit[active].log_softmax(-1)).sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            append(out/"loss.jsonl",dict(epoch=epoch,loss=float(loss.detach())))
            if epoch in (5,10,20):
                chk=Network()
                chk.load_state_dict(net.state_dict())
                path=out/f"epoch-{epoch:02}.pt"
                torch.save(chk.state_dict(),path)
                score=evaluate(dev,chk.eval(),out,f"epoch-{epoch:02}")
                if best is None or score>best:
                    best=score
                    (out/"frozen.pt").write_bytes(path.read_bytes())
        return
    net.load_state_dict(torch.load(HERE/"runs/L01s/frozen.pt",weights_only=True,map_location="cpu"))
    net.cuda()
    opt=torch.optim.Adam((p for p in net.parameters() if p.requires_grad),lr=.002)
    cases=bank("train")
    groups={f0:[row for row in cases if row["family"]==f0] for f0 in sorted({r["family"] for r in cases})}
    rng=np.random.default_rng(20702)
    best=None
    for update in range(1,9):
        sample=[groups["terraces"][j] for j in rng.choice(len(groups["terraces"]),10,replace=False)]
        sample.extend(g[int(rng.integers(len(g)))] for f0,g in groups.items() if f0!="terraces")
        sample.append(cases[int(rng.integers(len(cases)))])
        original={k:p.detach().clone() for k,p in net.named_parameters() if p.requires_grad}
        opt.zero_grad()
        panel=[]
        for row in sample:
            result,items=episode(row,net,rng=rng)
            reward=result["success"]-.001*min(result["steps"],150)
            append(out/"train.jsonl",dict(**result,update=update,reward=reward))
            if not items: continue
            gs,ss,bs,aa=zip(*items)
            inputs=[torch.from_numpy(np.stack(arr)).cuda() for arr in (gs,ss,bs)]
            logits=net(*inputs)[0]
            a=torch.tensor(aa,device="cuda")[:,None]
            loss=-(reward-.5)*(logits/.7).log_softmax(-1).gather(1,a).sum()/len(sample)
            loss.backward()
            panel.append(([v[:8] for v in inputs],logits[:8].detach()))
        norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.))
        opt.step()
        with torch.no_grad():
            change=max(float((p-original[k]).abs().max()) for k,p in net.named_parameters() if k in original)
            logit_change=max((float((net(*x)[0]-old).abs().max()) for x,old in panel),default=0.)
            flips=sum(int((net(*x)[0].argmax(-1)!=old.argmax(-1)).sum()) for x,old in panel)
        append(out/"updates.jsonl",dict(update=update,gradient=norm,weights=change,logits=logit_change,
            flips=flips,device="cuda",gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()))
        if update==1 and (change<=0 or logit_change<=0):
            raise RuntimeError("no demonstrated RL update")
        if update in (4,8):
            chk=Network()
            chk.load_state_dict(net.state_dict())
            path=out/f"rl-{update:02}.pt"
            torch.save(chk.state_dict(),path)
            score=evaluate(dev,chk.eval(),out,f"rl-{update:02}")
            if best is None or score>best:
                best=score
                (out/"frozen.pt").write_bytes(path.read_bytes())


if __name__=="__main__":
    main()
