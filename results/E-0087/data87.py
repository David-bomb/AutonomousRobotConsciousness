"""Train-only label export. No inference path imports the oracle or witnesses."""
import sys
import time
from functools import lru_cache
import numpy as np
from common87 import HERE,RUN,J01,TRAIN,admitted,sha,read,rows,append,write,output
from policy_impl import SYMBOLS,MOVES,BlindView,address_weights,encode,opening_fields


def decode(a):
    alphabet=np.frombuffer(("!"+SYMBOLS).encode(),np.uint8)
    return tuple(bytes(r).decode() for r in alphabet[a])


def witnessed(grid,commands,ticks):
    start=next((x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c=="A")
    h,w=len(grid),len(grid[0])
    x,y=start
    visible=np.zeros((h,w),bool)
    masks={}
    for t in range(max(ticks)+1):
        visible[max(0,y-1):min(h,y+2),max(0,x-1):min(w,x+2)]=True
        if t in ticks:
            masks[t]=(visible.copy(),(x,y))
        if t<max(ticks):
            dx,dy=MOVES[int(commands[t])].value
            x+=dx
            y+=dy
    return masks


def prepare(row,entry,out):
    name=row["name"]
    src=J01/entry["observed"]
    if sha(src)!=entry["xsha"]:
        raise ValueError(f"{name} observation SHA")
    grid=row["grid"]
    board=np.frombuffer("".join(grid).encode(),np.uint8).reshape(len(grid),-1)
    w=board.shape[1]
    samples=np.unique(np.linspace(0,entry["samples"]-1,4).round().astype(int))
    visited=witnessed(grid,entry["moves"],set((4*samples).tolist()))
    packed={k:[] for k in ("input","legal","truth","seen","weight","group")}
    with np.load(src) as f:
        memory,window,observ=f["memory"],f["window"],f["observation"]
        for i in samples:
            x,y,dx,dy,fd,rd,last,moved=map(int,observ[i])
            view=BlindView(decode(memory[i]),decode(window[i]),(x,y),dx,dy,
                          None if fd<0 else fd,None if rd<0 else rd,
                          None if last<0 else MOVES[last],None if moved<0 else bool(moved))
            inp,legal=encode(view)
            goal=(y+dy)*w+x+dx
            truth=opening_fields(board,y*w+x,goal,legal,speculative=False)
            bit=(truth.astype(np.uint16)*(1<<np.arange(8)[:,None,None])).sum(0).astype(np.uint8)
            seen,pos=visited[4*i]
            assert pos==(x,y) and board.flat[goal]==ord("B")
            group=np.zeros(board.shape,np.uint8)
            group[board==ord("F")]=2
            group[board==ord("R")]=3
            group.flat[goal]=1
            for k,val in zip(packed,(inp,legal,bit,seen,address_weights(view),group)):
                packed[k].append(val)
    file=out/(name+".npz")
    np.savez_compressed(file,**{k:np.stack(v) for k,v in packed.items()})
    return dict(name=name,family=row["family"],shape=list(board.shape),indices=samples.tolist(),
                j01_role=entry["role"],frames=len(samples),file=sha(file),observed=entry["xsha"])


def prepare_set(out,names):
    start=time.monotonic()
    bank={r["name"]:r for r in rows(admitted(TRAIN))}
    index={r["name"]:r for r in rows(admitted(J01/"index.jsonl"))}
    for name in names:
        append(out/"maps.jsonl",prepare(bank[name],index[name],out))
    return time.monotonic()-start


def dataset():
    out=output("F87-D")
    spec=read(RUN/"F87-P/result.json")
    split=read(RUN/"F87-LOCK/split.json")
    n=spec["maps"]
    elapsed=prepare_set(out,split["fit"][:n]+split["held"])
    write(out/"result.json",dict(train=n,held=len(split["held"]),seconds=elapsed,
                                 manifest=sha(out/"maps.jsonl")))


@lru_cache(maxsize=24)
def load_map(out,name):
    with np.load(out/(name+".npz")) as f:
        return {k:f[k] for k in f.files}


if __name__=="__main__":
    dataset()
