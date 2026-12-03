"""V87-DATA: independent T01 panel and archived view/teacher checks, no new rides."""
from collections import Counter,deque
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ROOT=EXP.parents[1]
RUN=EXP/"runs"
sys.path.insert(0,str(EXP))
from policy_impl import BlindView, MOVES, encode, address_weights
from graphs import DIR

TRAIN=ROOT/"results/E-0020/train-t01/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
J01=ROOT/"results/E-0047/runs/J01"
ROLES=ROOT/"results/E-0041/runs/Y-SPLIT0/split.json"


def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def key(grid):
    a=np.array([[c!="#" for c in row] for row in grid],bool)
    yy,xx=np.where(a)
    a=a[yy.min():yy.max()+1,xx.min():xx.max()+1]
    return min((v.shape,v.tobytes()) for t in range(4) for rot in (np.rot90(a,t),) for v in (rot,np.fliplr(rot)))


def adjacency(grid):
    h,w=len(grid),len(grid[0])
    free={(x,y) for y in range(h) for x in range(w) if grid[y][x]!="#"}
    out={}
    for x,y in free:
        out[x,y]=[(i,(x+dx,y+dy)) for i,(dx,dy) in enumerate(DIR)
                  if {(x+dx,y+dy),(x,y+dy),(x+dx,y)}<=free]
    return out


def wave(adj,starts,finish=None):
    q=deque(starts)
    length=dict.fromkeys(starts,0)
    while q:
        p=q.popleft()
        if p==finish:
            continue
        for _,n in adj[p]:
            if n not in length:
                length[n]=length[p]+1
                q.append(n)
    return length


def bits(adj,position,goal,h,w):
    best=np.full((h,w),np.iinfo("int32").max,np.int32)
    result=np.zeros((h,w),np.uint8)
    for a,n in adj[position]:
        for (x,y),d in wave(adj,[n],goal).items():
            if (x,y)==position:
                continue
            if d+1<best[y,x]:
                best[y,x]=d+1
                result[y,x]=0
            if d+1==best[y,x]:
                result[y,x]|=1<<a
    return result


def decode(a):
    alphabet=np.array(list("!?#.FRB"))
    return tuple("".join(row) for row in alphabet[a])


def main(recheck=False):
    export_threads=torch.get_num_threads()
    torch.set_num_threads(1)
    pins=read(RUN/"F87-LOCK/inputs.json")["pins"]
    assert all(sha(ROOT/k)==v for k,v in pins.items())
    bank={r["name"]:r for r in rows(TRAIN)}
    split=read(RUN/"F87-LOCK/split.json")
    roles=read(ROLES)
    fams=sorted({r["family"] for r in bank.values()})
    seen={key(r["grid"]) for r in rows(DEV)}
    assert len(seen)==100
    golden={t:[] for t in split}
    for fam in fams:
        for role,sets in (("held",[("held",20)]),("fit",[("pilot",2),("fit",100),("rl",16)])):
            ranked=iter(sorted((n for n in roles[role] if bank[n]["family"]==fam),
                               key=lambda n:sha256(("87001/"+n).encode()).digest()))
            for tag,count in sets:
                block=[]
                while len(block)<count:
                    name=next(ranked)
                    k=key(bank[name]["grid"])
                    if k not in seen:
                        seen.add(k)
                        block.append(name)
                golden[tag].append(block)
    assert split=={t:[n for group in zip(*blocks) for n in group] for t,blocks in golden.items()}
    manifest={r["name"]:r for r in rows(RUN/"F87-D/maps.jsonl")}
    origin={r["name"]:r for r in rows(J01/"index.jsonl")}
    sample=[n for fam in fams for n in [n for n in split["held"] if bank[n]["family"]==fam][:2]]
    counts=Counter()
    errors={n:[] for n in ("one","default")}
    for name in sample:
        raw=bank[name]["grid"]
        src=origin[name]
        h,w=len(raw),len(raw[0])
        def pts(c):
            return [(x,y) for y,row in enumerate(raw) for x,k in enumerate(row) if k==c]
        p,goal=pts("A")[0],pts("B")[0]
        grid=[r.replace("A",".") for r in raw]
        adj=adjacency(grid)
        sensors=[wave(adj,pts(c)) for c in "FR"]
        mem=[[c if c in "FR" else "?" for c in line] for line in grid]
        seen_cells=np.zeros((h,w),bool)
        m=manifest[name]
        obs=J01/src["observed"]
        transformed=RUN/f"F87-D/{name}.npz"
        assert sha(obs)==src["xsha"]==m["observed"] and sha(transformed)==m["file"]
        ticks={4*i:(k,i) for k,i in enumerate(m["indices"])}
        with np.load(obs) as captured,np.load(transformed) as saved:
            for t in range(max(ticks)+1):
                x,y=p
                window=[]
                for yy in range(y-1,y+2):
                    line=[]
                    for xx in range(x-1,x+2):
                        v="#"
                        if (0<=xx<w and 0<=yy<h):
                            mem[yy][xx]=v=grid[yy][xx]
                            seen_cells[yy,xx]=True
                        line.append(v)
                    window.append("".join(line))
                if t in ticks:
                    k,i=ticks[t]
                    memory=tuple("".join(row) for row in mem)
                    window=tuple(window)
                    assert decode(captured["memory"][i])==memory and decode(captured["window"][i])==window
                    fd,rd=[field.get(p) for field in sensors]
                    prev=int(src["moves"][t-1]) if t else -1
                    state=[x,y,goal[0]-x,goal[1]-y, -1 if fd is None else fd,-1 if rd is None else rd,prev,1 if t else -1]
                    assert list(captured["observation"][i])==state
                    view=BlindView(memory,window,p,goal[0]-x,goal[1]-y,fd,rd,MOVES[prev] if t else None,True if t else None)
                    tensor,legal=encode(view)
                    np.testing.assert_array_equal(saved["input"][k],tensor)
                    np.testing.assert_array_equal(saved["legal"][k],legal)
                    estimated=address_weights(view)
                    if recheck:
                        torch.set_num_threads(export_threads)
                        alternative=address_weights(view)
                        torch.set_num_threads(1)
                        for label,values in (("one",estimated),("default",alternative)):
                            ref=saved["weight"][k]
                            err=float(np.abs(ref-values).max())
                            errors[label].append(dict(name=name,index=int(i),delta=err,
                                  top_agrees=bool(ref.argmax()==values.argmax()),support_agrees=bool(np.array_equal(ref>0,values>0))))
                    else:
                        np.testing.assert_allclose(saved["weight"][k],estimated,atol=1e-7,rtol=0.)
                    np.testing.assert_array_equal(saved["seen"][k],seen_cells)
                    teacher=bits(adj,p,goal,h,w)
                    np.testing.assert_array_equal(teacher,saved["truth"][k])
                    counts.update(frames=1,cells=h*w,positive=int((teacher>0).sum()))
                if t<max(ticks):
                    p=dict(adj[p])[int(src["moves"][t])]
        counts["maps"]+=1
    file="V87-DATA-R1.json" if recheck else "V87-DATA.json"
    with (HERE/file).open("x",encoding="utf-8") as f:
        json.dump(dict(panel_sizes={k:len(v) for k,v in split.items()},names=sample,counts=counts,
                       split_sha=sha(RUN/"F87-LOCK/split.json"),address_error=errors,default_threads=export_threads),f,indent=2)


if __name__=="__main__":
    main(sys.argv[1:]==["--r1"])
