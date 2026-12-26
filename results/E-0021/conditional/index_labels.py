"""Индекс готовой разметки по карте, кадру и конкретной точке, без симулятора."""
from hashlib import sha256
import gzip
import io
import json
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent
OUT=HERE/"runs"
T00=HERE.parents[2]/"results/E-0020/train-extra/train.jsonl"
EXPECTED="def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"
OFFSETS=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))


def shape(grid):
    a=np.asarray([[s!="#" for s in row] for row in grid],np.uint8)
    ys,xs=np.where(a)
    a=a[ys.min():ys.max()+1,xs.min():xs.max()+1]
    forms=[np.rot90(arr,n) for arr in (a,np.fliplr(a)) for n in range(4)]
    return min((v.shape,v.tobytes()) for v in forms)


def main():
    assert sha256(T00.read_bytes()).hexdigest()==EXPECTED
    levels={r["name"]:r["grid"] for r in map(json.loads,T00.read_text().splitlines())}
    trips=list(map(json.loads,(OUT/"G01d-trips.jsonl").read_text().splitlines()))
    assert len(trips)==1000
    forms=[set(),set()]
    path=OUT/"G01d-point-index.jsonl.gz"
    with path.open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as compressed, \
            io.TextIOWrapper(compressed,encoding="utf-8",newline="\n") as f:
        for shard in range(50):
            cursor=frame=0
            with np.load(OUT/f"labels-{shard:03}.npz") as data:
                kinds,ids=data["k"],data["sid"]
            for record in trips[shard*20:shard*20+20]:
                grid=levels[record["name"]]
                forms[int(shard%10==9)].add(shape(grid))
                width=len(grid[0])
                flat="".join(grid)
                x,y=flat.index("A")%width,flat.index("A")//width
                sites=[(i,k) for k,symbol in enumerate("BFR") for i,v in enumerate(flat) if v==symbol]
                for step,ch in enumerate(record["moves"]):
                    if step%3==0 and step<240:
                        pos=y*width+x
                        targets=[s for s,_ in sites if s!=pos]
                        kind=[k for s,k in sites if s!=pos]
                        stop=cursor+len(targets)
                        assert np.all(ids[cursor:stop]==frame) and np.array_equal(kinds[cursor:stop],kind)
                        f.write(json.dumps(dict(shard=shard,snapshot=frame,offset=cursor,
                             name=record["name"],step=step,position=[x,y],width=width,targets=targets))+"\n")
                        cursor,frame=stop,frame+1
                    dx,dy=OFFSETS[int(ch)]
                    x,y=x+dx,y+dy
            assert cursor==len(kinds)
    assert len(forms[0])==900 and len(forms[1])==100 and not forms[0]&forms[1]
    result=dict(fit_geometries=900,heldout_train_geometries=100,overlap_trimmed_D4=0,
                source="persisted G01d moves and T00 initial positions; no simulator",
                point_index_sha256=sha256(path.read_bytes()).hexdigest())
    (OUT/"G01d-index.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result)


if __name__=="__main__":
    main()
