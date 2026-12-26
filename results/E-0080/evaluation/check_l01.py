"""Audit every T01 fork without a new ride: reconstruct the witness prefixes, waves, labels and terminals."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from check_descent import HERE,ROOT,BlindView,MOVES,distances,graph

BR=HERE.parent
sys.path.insert(0,str(BR))
from sensor_policy import geometry
BANK=ROOT/"results/E-0020/train-t01/train.jsonl"
ROUTES=BANK.parent/"custodian/routes.jsonl"
OFF=tuple(m.value for m in MOVES)
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)

def stock(fuel,health,t,cell):
    return (100 if cell=="F" else fuel-1,
            100 if cell=="R" else health-int(t%2==0))

def observe(grid,memory,pos):
    x,y=pos
    h,w=len(grid),len(grid[0])
    window=[]
    for j in range(y-1,y+2):
        line=""
        for i in range(x-1,x+2):
            c=grid[j][i] if 0<=i<w and 0<=j<h else "#"
            if 0<=i<w and 0<=j<h:
                memory[j][i]=c
            line+=c
        window.append(line)
    return tuple(window)

def audit(tag,bank,names,witness):
    data_path=BR/f"L01-{tag}.npz"
    prim_path=BR/f"L01-{tag}-roots.jsonl"
    groups=Counter()
    maxima=[0,0]
    statuses=Counter()
    reported=iter(rows(prim_path))
    example=root=0
    with np.load(data_path,allow_pickle=False) as record:
        arrays={k:record[k] for k in record.files}
    for group,name in enumerate(names):
        case=bank[name]
        grid=tuple(row.replace("A",".") for row in case["grid"])
        path=witness[name]
        h,w=len(grid),len(grid[0])
        adj=graph(grid)
        sd=[distances(adj,[(x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c==kind]) for kind in "FR"]
        memory=[[c if c in "FR" else "?" for c in r] for r in grid]
        goal=next((x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c=="B")
        stops={round(i*(len(path)-2)/(min(6,len(path)-1)-1)) for i in range(min(6,len(path)-1))} if len(path)>2 else {0}
        fuel,health=case["fuel"],case["health"]
        last=None
        for t,(p,q) in enumerate(zip(path,path[1:])):
            pos=tuple(p)
            window=observe(grid,memory,pos)
            x,y=pos
            if t in stops:
                obs=next(reported)
                assert [obs[k] for k in ("name","group","root","t","position")]==[name,group,root,t,p]
                mem=tuple("".join(row) for row in memory)
                readings=[d.get(pos) for d in sd]
                legal=sorted(adj[pos])
                assert (obs["fuel"],obs["health"],obs["last_move"],obs["moved"])==(fuel,health,last,None if t==0 else True)
                assert (obs["dx"],obs["dy"])==(goal[0]-x,goal[1]-y)
                assert tuple(obs["memory"])==mem and tuple(obs["window"])==window and obs["distances"]==readings
                assert obs["legal"]==legal==[branch["action"] for branch in obs["branches"]]
                masks=[0,0]
                for branch in obs["branches"]:
                    a=branch["action"]
                    dest=adj[pos][a]
                    f,hp=stock(fuel,health,t+1,grid[dest[1]][dest[0]])
                    status="SUCCESS" if dest==goal else "EMPTY" if f==0 else "BROKEN" if hp==0 else "LIMIT" if t+1>=8*w*h else "RUNNING"
                    assert tuple(branch["position"])==dest and branch["status"]==status
                    after=[d.get(dest) for d in sd]
                    assert branch["distances"]==after
                    statuses[status]+=1
                    for k,r in enumerate(readings):
                        if r is not None and r>0 and after[k]==r-1:
                            masks[k]|=1<<a
                assert obs["masks"]==masks
                # Independently re-encode only the current public input for one root per map.
                raw=None
                if t==0:
                    v=BlindView(mem,window,pos,goal[0]-x,goal[1]-y,*readings,None,None)
                    raw=geometry(v)
                for k,r in enumerate(readings):
                    assert bool(masks[k])==(r is not None and r>0)
                    if r is not None:
                        maxima[k]=max(maxima[k],r)
                    if not masks[k]:
                        continue
                    assert arrays["labels"][example]==masks[k]-1 and arrays["kind"][example]==k
                    assert arrays["groups"][example]==group and arrays["roots"][example]==root
                    assert arrays["moves"][example]==sum(1<<a for a in legal)
                    assert arrays["readings"][example].tolist()==[-1 if d is None else d for d in readings]
                    if raw is not None:
                        assert np.array_equal(arrays["raw"][example],raw[k])
                        groups["verified_features"]+=1
                    groups["multiple_masks"]+=masks[k].bit_count()>1
                    example+=1
                root+=1
            last=OFF.index((q[0]-x,q[1]-y))
            next_pos=adj[pos][last]
            assert next_pos==tuple(q)
            fuel,health=stock(fuel,health,t+1,grid[q[1]][q[0]])
    assert next(reported,None) is None and all(len(a)==example for a in arrays.values())
    result=read(BR/"L01-end.json")[tag]
    assert (root,sum(statuses.values()),example,groups["multiple_masks"])==(result["roots"],result["branches"],result["examples"],result["multi"])
    return dict(maps=len(names),roots=root,examples=example,branches=sum(statuses.values()),terminal_counts=statuses,max_d=maxima,**groups,
                raw_sha256=sha(data_path),roots_sha256=sha(prim_path))

def main():
    assert sha(BANK)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    assert sha(ROUTES)=="c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9"
    bank=list(rows(BANK))
    ids=np.random.default_rng(8011).permutation(len(bank))
    expected={k:[bank[i]["name"] for i in ix] for k,ix in (("fit",ids[:1200]),("held",ids[1200:1440]),("rl",ids[1440:]))}
    assert expected==read(BR/"L01-split.json")
    by_name={r["name"]:r for r in bank}
    sampled=set(expected["fit"]+expected["held"])
    witness={r["name"]:r["path"] for r in rows(ROUTES) if r["name"] in sampled}
    results={tag:audit(tag,by_name,expected[tag],witness) for tag in ("fit","held")}
    with (HERE/"L01-audit.json").open("x",encoding="utf-8") as file:
        json.dump(results,file,indent=2)
    print(json.dumps(results))
if __name__=="__main__":
    main()
