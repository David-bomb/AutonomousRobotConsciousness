"""Независимые проверки AP-LOCK и геометрической разметки AP01. Только T01 и E18-dev."""
from collections import Counter,defaultdict,deque
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
J01=ROOT/"results/E-0047/runs/J01"
INDEX=J01/"index.jsonl"
BANK=ROOT/"results/E-0020/train-t01/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
PINS={INDEX:"13e480f67f16959bec713f60c67659df494554781ff2e0fe3fdf908fd6bd812c",
      BANK:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"}
sys.path.insert(0,str(ROOT))
from maze.environment import Environment, Status
from maze.levels import Level
from maze.interface import Move
MOVES=tuple(Move)
OFF=tuple(m.value for m in MOVES)
SYMBOL={"?":1,"#":2,".":3,"F":4,"R":5,"B":6}

def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def get(p):
    return json.loads(p.read_bytes())
def rows(p):
    if p in PINS and sha(p)!=PINS[p]:
        raise ValueError(f"unapproved source: {p}")
    return [json.loads(s) for s in p.read_bytes().splitlines()]
def write(p,data):
    with p.open("x",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)

def geometry_key(grid):
    a=np.array([[ch!="#" for ch in row] for row in grid],bool)
    y,x=np.nonzero(a)
    a=a[y.min():y.max()+1,x.min():x.max()+1]
    return min((v.shape,np.packbits(v).tobytes()) for angle in range(4)
               for q in [np.rot90(a,angle)] for v in (q,np.fliplr(q)))

def reconstruct(bank,index):
    by=defaultdict(list)
    assert len(bank)==len(index)==8000
    for i,(r,z) in enumerate(zip(bank,index,strict=True)):
        assert (r["name"],r["family"])==(z["name"],z["family"])
        by[r["family"]].append(i)
    assert len(by)==10 and all(len(g)==800 for g in by.values())
    def ordering(i,seed):
        return sha256(f"{seed}/{bank[i]['name']}".encode()).hexdigest()
    layers={k:[] for k in ("fit","rl","tune","held")}
    for family in sorted(by):
        base=sorted(by[family],key=lambda i:ordering(i,47001))
        tune,held,fit=base[:40],base[40:80],base[80:]
        for k,g in (("tune",tune),("held",held),("fit",fit)):
            assert all(index[i]["role"]==k for i in g)
        ranked=sorted(fit,key=lambda i:ordering(i,85001))
        for k,g in (("fit",ranked[:400]),("rl",ranked[400:580]),("tune",sorted(tune,key=lambda i:ordering(i,85001))),
                    ("held",sorted(held,key=lambda i:ordering(i,85001)))):
            layers[k].append(g)
    return layers

def lock():
    bank=rows(BANK);index=rows(INDEX);dev=rows(DEV)
    groups=reconstruct(bank,index)
    dest=BR/"runs/AP-LOCK"
    result=get(dest/"result.json")
    assert result["sha"]==sha(dest/"split.json") and result["names"]==sha(dest/"names.json")
    assert groups==get(dest/"split.json")
    names={k:[[bank[i]["name"] for i in g] for g in v] for k,v in groups.items()}
    assert names==get(dest/"names.json")
    ids={k:[i for g in gs for i in g] for k,gs in groups.items()}
    keys={k:[geometry_key(bank[i]["grid"]) for i in ii] for k,ii in ids.items()}
    keys["dev"]=[geometry_key(r["grid"]) for r in dev]
    crosses={k+"/"+l:len(set(keys[k])&set(keys[l])) for k in keys for l in keys if k<l}
    repeats={k:len(v)-len(set(v)) for k,v in keys.items()}
    write(HERE/"AV02.json",dict(crosses=crosses,within=repeats,roles={k:len(v) for k,v in ids.items()},
                                split_sha256=result["sha"],names_sha256=result["names"]))
    print("AV02",repeats,crosses)
    assert not any(crosses.values())

def adj(grid):
    h,w=len(grid),len(grid[0])
    def road(x,y):
        return 0<=x<w and 0<=y<h and grid[y][x]!="#"
    edges={}
    for y,row in enumerate(grid):
        for x,c in enumerate(row):
            if c!="#":
                edges[(x,y)]=[(a,(x+dx,y+dy)) for a,(dx,dy) in enumerate(OFF)
                               if road(x+dx,y+dy) and road(x+dx,y) and road(x,y+dy)]
    return edges

def distances(edges,targets,blocked):
    ds={t:0 for t in targets if t!=blocked}
    todo=deque(ds)
    while todo:
        p=todo.popleft()
        for _,q in edges[p]:
            if q!=blocked and q not in ds:
                ds[q]=ds[p]+1
                todo.append(q)
    return ds

def observation(view):
    x,y=view.position;h=len(view.memory);w=len(view.memory[0])
    gx,gy=x+view.dx,y+view.dy
    mem=np.array([[SYMBOL[s] for s in row] for row in view.memory],np.uint8)
    window=np.array([[SYMBOL[s] for s in row] for row in view.window],np.uint8)
    board=mem.copy();board[gy,gx]=6
    loc=np.zeros((17,17),np.uint8);weights=np.zeros((7,9,9),int)
    for iy,row in enumerate(board):
        for ix,c in enumerate(row):
            weights[c,9*iy//h,9*ix//w]+=1
            if abs(ix-x)<=8 and abs(iy-y)<=8:
                loc[iy-y+8,ix-x+8]=c
    over=(weights/np.maximum(weights.sum(0),1)).astype(np.float16)
    ds=(view.fuel_distance,view.repair_distance)
    obs=[x,y,view.dx,view.dy,*[-1 if d is None else d for d in ds],
         -1 if view.last_move is None else MOVES.index(view.last_move),
         -1 if view.moved is None else int(view.moved)]
    scal=np.array([x/max(1,w-1),y/max(1,h-1),view.dx/w,view.dy/h,np.log1p(w)/5,np.log1p(h)/5,
        *[-1 if d is None else np.log1p(d)/5 for d in ds],*[view.last_move==m for m in MOVES],
        view.moved is True,view.moved is None],np.float32)
    legal=np.array([all(view.window[j][i]!="#" for j,i in ((1+dy,1+dx),(1+dy,1),(1,1+dx)))
                    for dx,dy in OFF])
    return dict(memory=mem,window=window,observation=obs,local=loc,overview=over,scalar=scal,legal=legal)

def check_map(rec,bank,z,published):
    i=rec["i"];case=bank[i]
    grid=case["grid"];h=len(grid);w=len(grid[0])
    env=Environment(Level.parse("\n".join([case["name"],f'{case["fuel"]} {case["health"]}',*grid])))
    assert case["name"]==rec["name"]==z["name"] and sha(J01/z["observed"])==z["xsha"]
    edges=adj(grid);goal=env.level.goal
    sites={k:[p for p in edges if grid[p[1]][p[0]]==s] for k,s in enumerate("BFR")}
    fields={t:distances(edges,[t],goal if k else None) for k,ps in sites.items() for t in ps}
    readings=[distances(edges,sites[k],None) for k in (1,2)]
    archive=published/rec["file"]
    assert sha(archive)==rec["sha"]
    counts=Counter()
    with np.load(archive) as prog,np.load(J01/z["observed"]) as raw:
        n=len(raw["observation"])
        assert n==z["samples"]
        chosen=sorted(set(np.linspace(0,n-1,min(4,n)).round().astype(int).tolist()))
        assert np.array_equal(prog["sample_positions"],chosen)
        excludes=[];rowidx=0
        for t,command in enumerate(z["moves"]):
            if t%4==0 and t//4 in chosen:
                j=chosen.index(t//4)
                obs=env.view
                vs=observation(obs)
                for k,v in vs.items():
                    assert np.array_equal(raw[k][t//4],v),(i,t,k)
                    if k in ("local","overview","scalar","legal"):
                        assert np.array_equal(prog[k][j],v)
                pos=obs.position
                assert (obs.fuel_distance,obs.repair_distance)==tuple(r.get(pos) for r in readings)
                counts["roots"]+=1
                for kind,points in sites.items():
                    for tx,ty in points:
                        target=(tx,ty);field=fields[target]
                        expected=field.get(pos)
                        if target==pos or expected is None:
                            excludes.append(dict(position=t//4,kind=kind,target=[tx,ty],reason=
                                "at-address" if target==pos else "unreachable-before-goal"))
                            counts["skips"]+=1
                            continue
                        q=pos;moves=[];mask=np.zeros(8,bool)
                        for depth in range(min(8,expected)):
                            choices=[(a,vv) for a,vv in edges[q] if field.get(vv)==field[q]-1]
                            if depth==0:
                                mask[[a for a,_ in choices]]=True
                            a,q=choices[0];moves.append(a)
                        mv=np.full(8,-1,np.int8);mv[:len(moves)]=moves
                        dx=tx-pos[0];dy=ty-pos[1]
                        feat=np.asarray([dx,dy,dx/max(w-1,1),dy/max(h-1,1),tx/max(w-1,1),
                                         ty/max(h-1,1),kind==0,kind==1,kind==2],np.float32)
                        for name,value in (("slot",j),("target",feat),("moves",mv),("mask",mask),("distance",expected)):
                            assert np.array_equal(prog[name][rowidx],value),(i,t,name,rowidx)
                        counts["multi"]+=mask.sum()>1;counts["queries"]+=1
                        counts["prefix_steps"]+=len(moves)
                        rowidx+=1
            env.step(MOVES[int(command)])
        assert env.status is Status.SUCCESS and rec["queries"]==rowidx==len(prog["moves"])
        assert excludes==rec["excluded"]
    return {k:int(v) for k,v in counts.items()}

def labels(tag):
    clock=time.perf_counter()
    bank=rows(BANK);index=rows(INDEX);groups=reconstruct(bank,index)
    pilot=BR/"runs/AP01p";long=BR/"runs/AP01t"
    records=[(pilot,r) for r in rows(pilot/"index.jsonl")]
    if tag=="AV03t":
        records.extend((long,r) for r in rows(long/"index.jsonl"))
        expected={i for role,gs in groups.items() if role!="rl" for g in gs for i in g}
        assert len(records)==len(expected)==4800 and {r["i"] for _,r in records}==expected
        selected={g[0] for role,gs in groups.items() if role!="rl" for g in gs}
        roles={i:role for role,gs in groups.items() if role!="rl" for g in gs for i in g}
        assert all(r["role"]==roles[r["i"]] for _,r in records)
        # Полная проверка фиксированных артефактов, выборочная независимая переподготовка корней.
        for folder,r in records:
            assert sha(folder/r["file"])==r["sha"]
    else:
        selected={i for g in groups["fit"] for i in g[:2]}
        assert len(records)==len(selected)==20 and {r["i"] for _,r in records}==selected
    cases={};totals=Counter()
    for folder,r in records:
        if r["i"] in selected:
            out=check_map(r,bank,index[r["i"]],folder)
            cases[r["name"]]=out;totals.update(out)
    write(HERE/(tag+".json"),dict(maps=len(cases),total_files=len(records),totals=dict(totals),
                                 cases=cases,seconds=time.perf_counter()-clock))
    print(tag,len(cases),dict(totals))

if __name__=="__main__":
    stage,=sys.argv[1:]
    if stage=="AV02":
        lock()
    elif stage in ("AV03p","AV03t"):
        labels(stage)
    else:
        raise ValueError(stage)

