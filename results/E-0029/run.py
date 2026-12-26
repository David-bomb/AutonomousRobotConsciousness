"""Зарегистрированные фазы E-0029; два разрешённых банка."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
G=ROOT/"results/E-0021/conditional/runs"
DATA=HERE/"runs"
sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/"results/E-0018")]
from maze.environment import Environment, Status
from maze.grid import wave
from maze.levels import Level
from policy_impl import Model,Encoder,BlindView,MOVES,OFFSETS,routes
import numpy as np
import torch


FILES={"train":(ROOT/"results/E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
       "dev":(ROOT/"results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"),
       "g05":(G/"dagger-frozen.pt","a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"),
       "ref":(G/"G05-u12-dev.jsonl","ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"),
       "G02":(G/"G02-train.jsonl","c1bc8fc5442552b942cb649ab11a9fb682a0ef845ca05d0bd96bf757ce73c870"),
       "G05":(G/"G05-train.jsonl","fb490107614ac8717f0f2297b23e9d807810133f1e63973e7eb30d0bb3304976")}
J01T="fef6f091899a50a4fc49564afeaf6ce868e0c053d59d4bc41a0a9a0e5fc431a3"
INAMES=("site","branch","base_t","base_a","kind","near0")
LABELS=("cost","nearest","moves")
PAD={"base_t":-10000.,"base_a":-10000.,"kind":-1,"near0":-10000.,"cost":10000.}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(key):
    p,hash_=FILES[key]
    if sha(p)!=hash_:
        raise ValueError(f"{key} SHA mismatch")
    return p


def save(name,data):
    (DATA/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def append(name,data):
    with (DATA/name).open("a",encoding="utf-8") as f:
        f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+"\n")


def entries(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def bank(split):
    if split not in ("train","dev"):
        raise ValueError(split)
    rows={}
    for r in entries(checked(split)):
        lvl=Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))
        rows[lvl.title]=(r["family"],lvl)
    assert len(rows)=={"train":3000,"dev":100}[split]
    return rows


def weights(net,name):
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},DATA/name)


def load(name,device="cpu"):
    net=Model().to(device)
    net.load_state_dict(torch.load(DATA/name,weights_only=True,map_location=device))
    return net.eval()


def tensors(features,device="cpu"):
    return tuple(torch.as_tensor(z,device=device,dtype=(torch.int64 if k=="kind" else torch.float32))
                 for k,z in zip(INAMES,features))


def pad(samples,names):
    length=max(len(v[0]) for v in samples)
    result=[]
    for j,key in enumerate(names):
        exemplar=samples[0][j]
        a=np.full((len(samples),length,*exemplar.shape[1:]),PAD.get(key,0),dtype=exemplar.dtype)
        for i,sample in enumerate(samples):
            a[i,:len(sample[j])]=sample[j]
        result.append(a)
    return result


def trip(case,net,mode="full",rng=None):
    fam,lvl=case
    env=Environment(lvl)
    encode=Encoder(net.legacy)
    seq,points,traces,rewards,history=[],[],[],[],[]
    contradictory=[]
    @lru_cache(maxsize=256)
    def decide(view):
        z,(sites,t0,_,bad)=encode(view)
        with torch.no_grad():
            pl,al,_=net(*tensors(z))
            kind=z[4]
            t=int(pl.argmax())
            in_type=(kind==kind[t0])&(z[2]>-999)
            typed=int(pl.masked_fill(~torch.from_numpy(in_type),-10000.).argmax())
            turns=al.argmax(-1).numpy()
            det=(t,typed,t0)
            diag=(int(sites[t0]),int(sites[typed]),int(sites[t]),int(kind[t0]),int(kind[t]),
                  int(turns[t0]),int(turns[typed]),int(turns[t]),int(in_type.sum()))
            if rng is None:
                return z,sites,det,turns,diag,None,None,bad
            pp=(pl/.65).softmax(-1).numpy().astype(float)
            ap=(al/.65).softmax(-1).numpy().astype(float)
            return z,sites,det,turns,diag,pp/pp.sum(),ap/ap.sum(1,keepdims=True),bad

    while env.status is Status.RUNNING:
        z,sites,dec,turns,diag,pp,ap,bad=decide(BlindView.observe(env.view))
        if bad:
            contradictory.append([env.steps,bad])
        if rng is None:
            target=dec[{"full":0,"type":1,"point":2}[mode]]
            a=int(turns[target])
        else:
            target=int(rng.choice(len(sites),p=pp))
            a=int(rng.choice(8,p=ap[target]))
            history.append((z,target,a))
        points.append(int(sites[target]))
        traces.append(diag)
        f,r=env.refuels,env.repairs
        env.step(MOVES[a])
        seq.append(str(a))
        if rng is not None:
            rewards.append(-.002+(env.status is Status.SUCCESS)+.08*(f==0<env.refuels)+.08*(r==0<env.repairs))
    out=dict(name=lvl.title,family=fam,status=env.status.name,success=int(env.status is Status.SUCCESS),
             steps=env.steps,refuels=env.refuels,repairs=env.repairs,moves="".join(seq),points=points,
             contradictory_bounds=contradictory)
    if rng is None:
        out["counterfactual"]=traces
    return out,history,rewards


def evaluate(cases,net,tag,mode="full"):
    stats=Counter()
    families=Counter()
    out=DATA/(tag+"-dev.jsonl")
    if out.exists():
        raise FileExistsError(out)
    cf=Counter()
    for fam,lvl in cases.values():
        row,_,_=trip((fam,lvl),net,mode)
        append(out.name,row)
        families[fam]+=row["success"]
        stats[row["status"]]+=1
        for base,typed,full,kbase,kfull,abase,atyped,afull,n in row["counterfactual"]:
            cf["steps"]+=1
            cf["multi_original_type"]+=kbase!=0 and n>=2
            cf["type_new_station"]+=typed!=base
            cf["type_new_move"]+=atyped!=abase
            cf["full_new_type"]+=kbase!=kfull
            cf["full_new_station_same_type"]+=kbase==kfull and full!=base
    score=dict(success=stats["SUCCESS"],statuses=dict(stats),families=dict(families),cf=dict(cf))
    save(tag+"-score.json",score)
    print(tag,score,flush=True)
    return stats["SUCCESS"]


def start():
    torch.manual_seed(29001)
    net=Model().eval()
    net.legacy.load_state_dict(torch.load(checked("g05"),weights_only=True,map_location="cpu"))
    weights(net,"before.pt")
    evaluate(bank("dev"),net,"O00")
    def ids(path):
        return {r["name"]:(r["status"],r["moves"]) for r in entries(path)}
    original,ours=ids(checked("ref")),ids(DATA/"O00-dev.jsonl")
    diffs=[n for n in original if original[n]!=ours.get(n)]
    save("O00-match.json",dict(matched=100-len(diffs),differences=diffs,reference=FILES["ref"][1]))
    if diffs:
        raise RuntimeError("Initial hybrid differs from frozen G05")


def collect():
    bank_=bank("train")
    net=load("before.pt")
    prev={r["name"] for phase in ("G02","G05") for r in entries(checked(phase))}
    shards=[ROOT/f"results/E-0020/vision/runs/J01t/shard-{i:03}.json" for i in range(50)]
    if hashlib.sha256(b"".join(bytes.fromhex(sha(p)) for p in shards)).hexdigest()!=J01T:
        raise ValueError("J01t digest")
    seen=set()
    for i,path in enumerate(shards):
        block=[]
        for archive in json.loads(path.read_text(encoding="utf-8")):
            name=archive["name"]
            if name in seen:
                raise ValueError("duplicate map")
            seen.add(name)
            fam,lvl=bank_[name]
            env=Environment(lvl)
            encode=Encoder(net.legacy)
            split="fit" if i%10!=9 else ("drop" if name in prev else "diagnostic")
            picks=set(np.linspace(0,len(archive["moves"])-1,min(12,len(archive["moves"])),dtype=int))
            w=len(lvl.grid[0])
            table=None
            for step,ch in enumerate(archive["moves"]):
                if step in picks and split!="drop":
                    z,(sites,t0,used,bad)=encode(BlindView.observe(env.view))
                    kind=z[4]
                    if table is None:
                        table=np.full((len(sites),len(lvl.grid)*w),10000,np.int16)
                        for k,site in enumerate(sites):
                            for (xx,yy),d,_ in wave(lvl.grid,[(int(site%w),int(site//w))]):
                                table[k,yy*w+xx]=d
                    xx,yy=env.position
                    pos=yy*w+xx
                    ini=table[:,pos].astype(float)
                    cost=routes(ini,table[:,sites],kind,used)[0].astype(np.float32)
                    nearest=np.zeros(len(sites),bool)
                    for k in (1,2):
                        m=kind==k
                        if m.any() and (env.view.fuel_distance,env.view.repair_distance)[k-1] is not None:
                            nearest[m]=ini[m]==ini[m].min()
                    eligible=np.array(["#" not in (env.view.window[1+dy][1+dx],env.view.window[1][1+dx],
                                                  env.view.window[1+dy][1]) for dx,dy in OFFSETS])
                    dest=np.where(eligible,pos+OFFSETS[:,1]*w+OFFSETS[:,0],pos)
                    correct=eligible&(table[:,dest]==ini[:,None]-1)
                    assert not np.any(nearest & (z[5]<-999))
                    packed=(z[0].astype(np.float16),z[1].astype(np.float16),*z[2:],cost,nearest,correct)
                    append("O01d-index.jsonl",dict(shard=i,row=len(block),name=name,step=step,
                            position=pos,sites=sites.tolist(),original_point=t0,split=split,contradictory_bounds=bad))
                    block.append(packed)
                env.step(MOVES[int(ch)])
            assert env.steps==archive["steps"] and env.status.name==archive["status"]
            append("O01d-trips.jsonl",dict(name=name,family=fam,split=split,steps=env.steps,
                   status=env.status.name,moves=archive["moves"]))
        packed=pad(block,INAMES+LABELS)
        target=DATA/f"o-labels-{i:03}.npz"
        np.savez_compressed(target,**dict(zip(INAMES+LABELS,packed)))
        append("O01d-shards.jsonl",dict(index=i,split="diagnostic" if i%10==9 else "fit",
               snapshots=len(block),sha256=sha(target)))
        print("O01d",i,len(block),flush=True)
    assert len(seen)==1000


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",choices=("O00","O01d","O01s","O02","O03t","O03p"))
    tag=parser.parse_args().run
    DATA.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (DATA/(tag+"-started.json")).open("x",encoding="utf-8") as f:
        json.dump(dict(start=time.time(),code={p.name:sha(p) for p in HERE.glob("*.py")},
                       torch=str(torch.__version__),numpy=np.__version__,python=sys.version,
                       hashes={k:v[1] for k,v in FILES.items()}),f)
    try:
        if tag in {"O01s","O02"}:
            gpu=torch.cuda.get_device_properties(0)
            torch.cuda.set_per_process_memory_fraction(min(1.,.8*1024**3/gpu.total_memory))
            save(tag+"-gpu.json",dict(device=gpu.name,total=gpu.total_memory,limit=int(.8*1024**3)))
        if tag=="O00":
            start()
        elif tag=="O01d":
            collect()
        elif tag in ("O03t","O03p"):
            evaluate(bank("dev"),load("frozen.pt"),tag,"type" if tag=="O03t" else "point")
        else:
            from train_order import fit,reinforce
            (fit if tag=="O01s" else reinforce)()
        save(tag+"-complete.json",dict(end=time.time()))
    except BaseException:
        save(tag+"-failed.json",dict(end=time.time(),traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
