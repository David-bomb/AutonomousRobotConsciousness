"""Verify observationally identical training approaches in physically different connected trees."""
import argparse
import ctypes as ct
from functools import lru_cache
import json
import numpy as np
import torch
from clone_wave4 import HERE,SOURCE,env_for,MOVES
from global_atlas import parent
from goal_model import observed_input
from late_opportunities import advance,teacher,Status

OUT=HERE/"twin-observations"


@lru_cache(1)
def native():
    ivec=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    fn=ct.CDLL(str(HERE/"twin_trees.dll")).twin_exchanges
    fn.argtypes=[ct.c_char_p,ct.c_char_p,*([ct.c_int]*4),ivec,ct.c_int,ct.c_int,ct.c_uint,ivec,ivec]
    fn.restype=ct.c_int
    return fn


def mask(values):
    return sum(1<<int(i) for i in np.flatnonzero(values))


def describe(env,oracle):
    q=oracle.scores(env)
    return dict(safe=mask(q<teacher.INF),best=mask((q<teacher.INF)&(q==q.min())),
                fuel=mask(oracle.gradients(env)[:,0]==0),repair=mask(oracle.gradients(env)[:,1]==0))


def choose_frames(row,trajectory):
    moves=bytes.fromhex(trajectory["early"])
    env=env_for(row);items=[];views=[env.view];pairs=[(None,None)]
    for t,a in enumerate(moves):
        v=env.view
        if t:
            allowed=sum(v.window[1+dy][1+dx]!="#" and (not dx or not dy or
                        (v.window[1][1+dx]!="#" and v.window[1+dy][1]!="#")) for dx,dy in (m.value for m in MOVES))
            if allowed>1:
                slack=min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
                items.append((t,abs(slack),v.position))
        pairs.append(advance(env,a));views.append(env.view)
    changes={step for step,own,a in trajectory["changes"]}
    order=sorted(items,key=lambda item:(item[0] not in changes,item[1],item[0]))
    times=[]
    for t,_,p in order:
        if all(views[j].position!=p for j in times):times.append(t)
        if len(times)==2:break
    return sorted(times),views,pairs,moves


def measure(i,row):
    source=json.loads((HERE/"recovery-rollin"/f"{i:05}.json").read_bytes())
    assert source["geometry"]==row["geometry"]
    grid=row["grid"];w=len(grid[0]);h=len(grid);cells="".join(grid)
    results=[];images=[];perms=[];qs=[]
    if row["family"] in ("corridors","branching"):
        times,views,pairs,moves=choose_frames(row,source)
        for t in times:
            view,pair=views[t],pairs[t]
            anchors=np.asarray([[v.position[0]+w*v.position[1],v.fuel_distance,v.repair_distance] for v in views[:t+1]],np.int32)
            out=np.empty((12,3),np.int32);stats=np.zeros(6,np.int32)
            num=native()(cells.encode(),"".join(view.memory).encode(),w,h,row["fuel"],row["health"],
                         anchors,len(anchors),384,(int(row["geometry"][:8],16)^t^29113061)&0xffffffff,out,stats)
            assert 0<=num<=12,(i,t,num)
            variants=[];source_env=env_for(row)
            for a in moves[:t]:advance(source_env,a)
            base=describe(source_env,teacher.Teacher(source_env.level))
            q=parent().adjust(view,pair);raw,perm=observed_input(view,pair)
            images.append(raw[0]);perms.append(perm);qs.append(q)
            for door,wall,enriched in out[:num]:
                assert cells[door]=="#" and cells[wall]=="." and all(view.memory[p//w][p%w]=="?" for p in (door,wall))
                new=list(cells);new[door]=".";new[wall]="#"
                alt=env_for(dict(row,grid=["".join(new[k:k+w]) for k in range(0,len(new),w)]))
                previous=(None,None)
                for j in range(t+1):
                    assert alt.view==views[j] and previous==pairs[j] and alt.status==Status.RUNNING
                    if j<t:previous=advance(alt,moves[j])
                label=describe(alt,teacher.Teacher(alt.level))
                variants.append(dict(opened=int(door),closed=int(wall),enriched=bool(enriched),**label))
            results.append(dict(t=t,prefix=moves[:t].hex(),base=base,variants=variants,counts=stats.tolist()))
    dst=OUT/f"{i:05}.npz";tmp=dst.with_suffix(".partial.npz")
    np.savez_compressed(tmp,image=images,perm=perms,prior=qs,geometry=row["geometry"])
    tmp.replace(dst)
    dst=OUT/f"{i:05}.json";tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(geometry=row["geometry"],family=row["family"],frames=results),separators=(",",":")),encoding="utf8")
    tmp.replace(dst)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("begin",type=int);p.add_argument("end",type=int)
    a=p.parse_args();assert 0<=a.begin<a.end<=2400
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);rows=SOURCE.read_bytes().splitlines()
    for i in range(a.begin,a.end):
        if not (OUT/f"{i:05}.json").exists():measure(i,json.loads(rows[i]))
        if (i+1-a.begin)%50==0:print(i+1,flush=True)
