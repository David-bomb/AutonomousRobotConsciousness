"""Real supervised geometry and action labels over full-size partially observed training maps."""
import argparse
import json
import numpy as np
from clone_wave4 import OUT,SOURCE,env_for,MOVES
from global_atlas import HERE,SIDE,features,board
from loss_frontier import teacher
from maze.grid import destination, wave
from maze.environment import Status

DEST=HERE/"atlas-training"


def collect(start,count):
    assert 0<=start and start+count<=8000
    DEST.mkdir(exist_ok=True)
    rows=SOURCE.read_bytes().splitlines()
    for i in range(start,start+count):
        target=DEST/f"{i:05}.npz"
        if target.exists():continue
        row=json.loads(rows[i])
        env=env_for(row)
        oracle=teacher.Teacher(env.level)
        ds=[*oracle.distances,{p:d for p,d,_ in wave(env.level.grid,[env.level.goal])}]
        truth=np.full((3,SIDE,SIDE),255,np.uint8)
        for k,distance in enumerate(ds):
            for (x,y),n in distance.items(): truth[k,y,x]=min(n,200)
        rng=np.random.default_rng(299801+i)
        prefix=None
        if i<2000:
            with np.load(OUT/f"{i:05}.npz") as z:prefix=z["actions"]
        mode=int(rng.integers(3))
        images=[];states=[];labels=[]
        pair=(None,None)
        for step in range(len(prefix) if prefix is not None else 70):
            if env.status!=Status.RUNNING or (prefix is None and env.repairs and env.refuels):break
            values=oracle.scores(env)
            v=env.view
            points=[destination(env.level.grid,v.position,m) for m in MOVES]
            mask=np.array([q is not None for q in points])
            directions=np.full((8,5),-1,np.int8)
            for a,q in enumerate(points):
                if q is None:continue
                directions[a,:3]=[d[q]<d[v.position] for d in ds]
                directions[a,3]=values[a]<teacher.INF
                directions[a,4]=values[a]<teacher.INF and values[a]==values.min()
            if mask.sum()>1 and (step==0 or rng.random()<.67) and len(images)<32:
                img,state=features(v,pair)
                images.append(img);states.append(state);labels.append(directions)
            if prefix is not None:
                chosen=int(prefix[step])
            else:
                # Vary legal trajectories before service while retaining on-map resource transitions.
                guided=mask & (directions[:,mode]==1)
                if not guided.any() or rng.random()<.60:guided=mask & (directions[:,4]==1)
                if not guided.any() or rng.random()<.12:guided=mask
                chosen=int(rng.choice(np.flatnonzero(guided)))
            pair=v.fuel_distance,v.repair_distance
            env.step(MOVES[chosen])
        tmp=target.with_suffix(".partial.npz")
        np.savez_compressed(tmp,image=images,state=states,labels=labels,distances=truth,
                            actual=board(env.level.grid),geometry=row["geometry"])
        tmp.replace(target)
        if (i-start+1)%250==0:print(i+1,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("start",type=int);p.add_argument("count",type=int)
    a=p.parse_args();collect(a.start,a.count)
