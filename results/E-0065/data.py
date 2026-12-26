from collections import Counter
import json
import multiprocessing
import os
from pathlib import Path
import traceback

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[key]="1"
from policy_impl import HERE,ROOT,BlindView,MOVES,np,sha,torch
from tree import layout,physical_graph,first_move,dijkstra
from maze.levels import Level
from maze.environment import Environment, Status

RUNS=HERE/"runs"
BANKS={"train":(HERE.parent/"E-0020/train-t01/train.jsonl","ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"),
       "dev":(HERE.parent/"E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
WIT=HERE.parent/"E-0020/train-t01/custodian/routes.jsonl"
WH="c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9"


def save(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(v) for v in p.read_bytes().splitlines()]
def log(p,v):
    with p.open("a",encoding="utf-8") as f:f.write(json.dumps(v,separators=(",",":"),allow_nan=False)+"\n")


def bank(split):
    p,s=BANKS[split]
    if sha(p)!=s:raise ValueError("Bank hash changed")
    rr=lines(p)
    assert len({r["name"] for r in rr})==(8000 if split=="train" else 100)
    return rr


def groups(rows):
    rng=np.random.default_rng(6501)
    train=[];held=[]
    for f,n,h in (("trees",320,96),("mazes",160,64)):
        ids=rng.permutation([i for i,r in enumerate(rows) if r["family"]==f]).tolist()
        train+=ids[:n];held+=ids[n:n+h]
    rest=sorted(set(range(len(rows)))-set(train)-set(held))
    rr=np.random.default_rng(6504)
    bins=[rr.permutation([i for i in rest if (rows[i]["family"]==f if f else rows[i]["family"] not in ("trees","mazes"))]).tolist() for f in ("trees","mazes",None)]
    rl=[]
    for u in range(32):
        block=sum((b[k*u:k*(u+1)] for b,k in zip(bins,(8,6,2))),[])
        rl+=rr.permutation(block).tolist()
    assert len(set(rl))==512 and not (set(rl)&(set(train)|set(held)))
    return train,held,rl


def env_for(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def truth(f,road):
    chosen=road.ravel()[f.door]
    implied=f.open.copy()
    implied.ravel()[f.door[chosen]]=True
    if not np.array_equal(implied,road):return None,"outside_or_loop"
    if int(chosen.sum())!=f.ncomp-1:return None,"edge_count"
    from tree import ex,connected_components
    if connected_components(ex.graph(f.ncomp,f.edge_a[chosen],f.edge_b[chosen]),directed=False,return_labels=False)!=1:
        return None,"disconnected_label"
    return f.door[chosen].tolist(),"label"


def collect(task):
    split,row,path=task
    env=env_for(row)
    h=len(row["grid"]);w=len(row["grid"][0])
    road=(np.frombuffer("".join(row["grid"]).encode(),np.uint8)!=ord("#")).reshape(h,w)
    g=physical_graph(road)
    events=[];seen=set();commands=[]
    for depth in (0.,.15,.30,.45,.65,.85):
        stop=min(len(path)-2,int(depth*(len(path)-1)))
        while env.steps<stop:
            x,y=env.position; dest=path[env.steps+1]
            m=next(m for m in MOVES if m.value==(dest[0]-x,dest[1]-y))
            env.step(m);commands.append(str(MOVES.index(m)))
            assert env.position==tuple(dest) and env.status is Status.RUNNING
        v=BlindView.observe(env.view);x,y=v.position;pos=y*w+x;goal=(y+v.dy)*w+x+v.dx
        e=dict(step=env.steps,depth=depth)
        if v in seen:
            e["reason"]="duplicate";events.append(e);continue
        seen.add(v)
        f,status=layout(v.memory,goal)
        if f is not None:
            target,status=truth(f,road)
            if target is not None:
                d,p=dijkstra(g,indices=pos,unweighted=True,return_predecessors=True)
                addresses=[goal]+[min(ss,key=lambda s:(max(abs(int(s)%w-x),abs(int(s)//w-y)),int(s))) for ss in f.stations if len(ss)]
                e.update(memory=v.memory,pos=pos,goal=goal,readings=[v.fuel_distance,v.repair_distance],
                    tree_doors=target,components=f.ncomp,addresses=[[int(t),first_move(p,pos,t,w)] for t in addresses if t!=pos])
        e["reason"]=status;events.append(e)
    return dict(name=row["name"],family=row["family"],split=split,commands="".join(commands),events=events)


def main():
    out=RUNS/"MT01";out.mkdir(parents=True,exist_ok=False)
    try:
        rows=bank("train"); train,held,_=groups(rows)
        assert sha(WIT)==WH
        wit={r["name"]:r["path"] for r in lines(WIT)}
        counts={}; maps={}
        with multiprocessing.get_context("spawn").Pool(2) as pool:
            for split,ids in (("train",train),("held",held)):
                cnt=Counter();usable=0
                for r in pool.imap(collect,[(split,rows[i],wit[rows[i]["name"]]) for i in ids],chunksize=2):
                    log(out/(split+".jsonl"),r)
                    cnt.update(e["reason"] for e in r["events"])
                    usable+=any(e.get("components",0)>1 for e in r["events"])
                counts[split]=cnt;maps[split]=usable
        save(out/"summary.json",dict(counts=counts,usable_maps=maps,T01=BANKS["train"][1],witness=WH,
            hashes={s:sha(out/(s+".jsonl")) for s in ("train","held")}))
        if min(maps.values())==0:raise ValueError("No compatible examples")
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise


if __name__=="__main__":main()
