"""J00/J01t. Native trip generation with an isolated train-only geometry teacher."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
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
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"results/E-0018")]
from maze.environment import Environment, Status
from maze.grid import destination, locations, wave
from maze.levels import Level
from policy import MOVES, BlindView
from policy_impl import Encoder,Policy,load_initial
import numpy as np
import torch


FILES={"J00":(ROOT/"results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"),
       "J01t":(HERE.parent/"train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea")}
WEIGHTS=HERE.parent/"itinerary/runs/I02/frozen.pt"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def parse(row):
    return Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))


class Teacher:
    def __init__(self,level):
        fuel,repair=[locations(level.grid,s) for s in "FR"]
        nodes=[level.goal,*fuel,*repair]
        self.kind=np.repeat([0,1,2],[1,len(fuel),len(repair)])
        self.width=len(level.grid[0])
        self.fields=np.full((len(nodes),self.width*len(level.grid)),1e4,np.float32)
        for i,p in enumerate(nodes):
            for (x,y),d,_ in wave(level.grid,[p]):
                self.fields[i,y*self.width+x]=d
        indices=np.array([p[1]*self.width+p[0] for p in nodes])
        self.first,self.second=np.array([(0,0)]+[(i,0) for i in range(1,len(nodes))]+[
            (i,j) for i in range(1,len(nodes)) for j in range(1,len(nodes)) if self.kind[i]!=self.kind[j]]).T
        self.middle=self.fields[self.first,indices[self.second]]
        self.last=self.fields[self.second,indices[0]]
        self.sites=indices

    def labels(self,env):
        pos=env.position[1]*self.width+env.position[0]
        neigh=[destination(env.level.grid,env.position,a) for a in MOVES]
        valid=np.array([p is not None for p in neigh])
        dest=np.array([p[1]*self.width+p[0] if p is not None else pos for p in neigh])
        # A forced first action may already reach B or an intermediate service.
        distance=self.fields[self.first[:,None],dest]+1
        total=distance+self.middle[:,None]+self.last[:,None]
        evidence=np.array([env.refuels>0,env.repairs>0],dtype=np.uint8)
        score=total.copy()
        for k in (1,2):
            if evidence[k-1] or not (self.kind==k).any():
                continue
            delay=np.where((self.kind[self.first]==k)[:,None],distance,
                np.where((self.kind[self.second]==k)[:,None],distance+self.middle[:,None],total))
            score+=1.65*delay
        score[self.sites[self.first]==pos]=1e6
        best=score.min(axis=0)
        best[dest==self.sites[0]]=0.
        best[~valid]=1e6
        target=(best < best.min()+1e-4).astype(np.float32)
        target/=target.sum()
        aux=np.zeros((3,8),np.uint8)
        for k in range(3):
            ids=self.kind==k
            if not ids.any():
                continue
            d0=self.fields[ids,pos].min()
            aux[k]=valid & (self.fields[ids][:,dest].min(axis=0)==d0-1)
        return target,aux,evidence,valid


def shard(job):
    out,index,items=job
    store={key:[] for key in ("local","global_grid","scalars","route","prior","action","aux","serviced")}
    outcomes=[]
    for seed,row in items:
        rng=np.random.default_rng(seed)
        level=parse(row)
        env=Environment(level)
        teacher,encoder=Teacher(level),Encoder()
        commands=[]
        while env.status is Status.RUNNING:
            p,aux,serviced,valid=teacher.labels(env)
            if env.steps%2==0 and env.steps<240:
                inputs=encoder.encode(BlindView.observe(env.view))
                for key,value in zip(store,(*inputs,p,aux,serviced),strict=True):
                    store[key].append(value)
            if rng.random()<.88:
                a=int(rng.choice(8,p=p.astype(float)/p.astype(float).sum()))
            else:
                options=valid.astype(float)
                if env.last_move is not None and env.moved:
                    options[MOVES.index(env.last_move)]*=2.0
                a=int(rng.choice(8,p=options/options.sum()))
            commands.append(str(a))
            env.step(MOVES[a])
        outcomes.append(dict(name=level.title,family=row["family"],seed=seed,status=env.status.name,
                             steps=env.steps,moves="".join(commands)))
    stem=f"shard-{index:03}"
    # Keep route/prior float32 to preserve logits and masked entries.
    np.savez_compressed(out/(stem+".npz"),**{k:np.stack(v) for k,v in store.items()})
    write(out/(stem+".json"),outcomes)
    return dict(file=stem+".npz",sha256=sha(out/(stem+".npz")),maps=len(items),samples=len(store["action"]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",choices=FILES)
    args=parser.parse_args()
    out=HERE/"runs"/args.run
    out.mkdir(parents=True,exist_ok=False)
    path,expected=FILES[args.run]
    if sha(path)!=expected or sha(WEIGHTS)!="2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695":
        raise ValueError("unapproved input")
    write(out/"inputs.json",dict(run=args.run,start=time.time(),bank_sha256=expected,
          files={p.name:sha(p) for p in (Path(__file__),HERE/"policy_impl.py",HERE/"route_base.py",WEIGHTS)}))
    rows=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if args.run=="J00":
        torch.manual_seed(20502)
        torch.set_num_threads(1)
        net=load_initial(WEIGHTS).eval()
        torch.save(net.state_dict(),out/"initial.pt")
        counters=Counter()
        with (out/"dev.jsonl").open("x",encoding="utf-8") as log:
            for row in rows:
                env=Environment(parse(row))
                agent=Policy(net)
                seq=[]
                while env.status is Status.RUNNING:
                    action=agent(BlindView.observe(env.view))
                    seq.append(str(MOVES.index(action)))
                    env.step(action)
                counters[env.status.name]+=1
                log.write(json.dumps(dict(name=row["name"],family=row["family"],status=env.status.name,
                    success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(seq)))+"\n")
                log.flush()
        write(out/"summary.json",dict(counts=counters,weights_sha256=sha(out/"initial.pt")))
        print(counters)
        return
    rng=np.random.default_rng(20501)
    selected=[]
    for fam in sorted({r["family"] for r in rows}):
        group=[r for r in rows if r["family"]==fam]
        selected.extend(group[i] for i in rng.choice(len(group),100,replace=False))
    rng.shuffle(selected)
    items=[(int(rng.integers(2**32)),row) for row in selected]
    write(out/"sample.json",[(s,row["name"]) for s,row in items])
    jobs=[(out,i//20,items[i:i+20]) for i in range(0,len(items),20)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=[]
        for result in pool.map(shard,jobs):
            results.append(result)
            print(result["file"],result["samples"],flush=True)
    write(out/"ready.json",dict(bank_sha256=expected,shards=results,n=sum(r["samples"] for r in results)))


if __name__=="__main__":
    main()
