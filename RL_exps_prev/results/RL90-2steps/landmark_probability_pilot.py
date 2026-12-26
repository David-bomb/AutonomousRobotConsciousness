"""Measure overlap of initial full generator witnesses before estimating conditional landmark probabilities."""
import argparse
from collections import Counter
import ctypes as ct
from functools import lru_cache
import json
import sys
from prepare_wave3 import HERE,ROOT,SURVEY,encode,put,digest
sys.path.insert(0,str(SURVEY))
from audit_fuel_gradient import Board
from clone_wave4 import env_for
from layout_weights import draw,evidence,descriptor
from global_atlas import parent


@lru_cache(1)
def inputs():
    import torch
    torch.set_num_threads(1)
    dll=ct.CDLL(str(SURVEY/"origin_witness.dll"))
    dll.origin_test.argtypes=[ct.c_char_p]*2+[ct.c_int]*8
    return (ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines(),dll


def run(i):
    raw,dll=inputs();directory=SURVEY/"landmark-probability-pilot";directory.mkdir(exist_ok=True)
    path=directory/f"{i:05}.json"
    if path.exists():return
    row=json.loads(raw[i]);env=env_for(row);v=env.view
    args=evidence(v,(None,None));mem,w,h,p,_,goal,fd,rd,_,_,fuel,hp=args
    own=int(parent().adjust(v,(None,None)).argmax())
    real="".join(row["grid"]).replace("A",".").encode()
    def matches(flat):return dll.origin_test(mem,flat,w,h,p,goal,fuel,hp,p,0)
    assert matches(real)>0
    original=Board(row)
    maps,stats=draw(args,32);rows=[]
    for flat,style in maps:
        count=matches(flat)
        if not count:continue
        copy=dict(row,grid=[flat[y*w:(y+1)*w].decode() for y in range(h)])
        x,y=v.position
        line=copy["grid"][y];copy["grid"][y]=line[:x]+"A"+line[x+1:]
        b=Board(copy)
        assert b.table[p]==original.table[p]
        direction=[int(b.lengths["F"][q]<fd) if q!=p else -1 for q in b.table[p]]
        _,_,viability=descriptor(flat,args)
        rows.append(dict(witnesses=count,style=style,good=viability[0].tolist(),gradient=direction))
    put(path,encode(dict(index=i,geometry=row["geometry"],family=row["family"],tier=row["tier"],own=own,
                         legal=[q!=p for q in original.table[p]],proposed=len(maps),compatible=rows,true_witnesses=matches(real))))


def summarize():
    stats=Counter();families={};files=[]
    for i in range(4000,4600):
        path=SURVEY/"landmark-probability-pilot"/f"{i:05}.json";files.append(path);r=json.loads(path.read_bytes())
        group=families.setdefault(r["family"],Counter());parts=r["compatible"]
        def differs(field):return any(len({d[field][a] for d in parts})>1 for a,legal in enumerate(r["legal"]) if legal)
        gradient=differs("gradient");viable=differs("good");choice=sum(r["legal"])>=2
        values=dict(maps=1,drawn=r["proposed"],compatible=len(parts),multi=int(len(parts)>=2),fuel_gradient=int(gradient and choice),
                    viability=int(viable and choice),ambiguous_choice=int((gradient or viable) and choice),
                    ambiguous_parent=int(choice and len({d["good"][r["own"]] for d in parts})>=2))
        group.update(values);stats.update(values)
    from pack_selection_runs import archive
    archive("landmark-probability-reset",files)
    out=dict(stats=stats,families=families,proceed=stats["ambiguous_choice"]>=25,plan=digest(HERE/"landmark-probability-plan.json"),
             archive=digest(HERE/"landmark-probability-reset.zip"))
    put(SURVEY/"landmark-probability-reset.json",encode(out));print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2);args=p.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as pool:
        for j,_ in enumerate(pool.map(run,range(4000,4600),chunksize=5)):
            if j%200==199:print(j+1,flush=True)
    summarize()
