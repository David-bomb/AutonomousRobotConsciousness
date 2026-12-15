"""Reconstruct public views from the archived atlas frames and label physical exit distances."""
import argparse

import numpy as np

from exit_distribution import HERE, MOVES, features

SYMBOL=np.frombuffer(b"?#.FRB!",np.uint8)


def collect(begin,end):
    out=HERE/"exit-distribution-data";out.mkdir(exist_ok=True)
    for lo in range(begin,end,100):
        path=out/f"{lo:05}.npz"
        if path.exists():continue
        bags={k:[] for k in ("x","cost","target","fuel","map","snapshot","action")}
        for i in range(lo,lo+100):
            with np.load(HERE/"atlas-training"/f"{i:05}.npz") as d:
                images=d["image"];states=d["state"];labels=d["labels"];actual=d["actual"]
                if not len(images):continue
                ys,xs=np.where(actual!=6);w=int(xs.max()+1);h=int(ys.max()+1)
                gy,gx=np.where(actual==5);assert len(gx)==1
                goal=(int(gx[0]),int(gy[0]))
                dist=d["distances"][2]
                selected=np.unique(np.linspace(0,len(images)-1,min(12,len(images)),dtype=int))
                for s in selected:
                    image=images[s][:h,:w]
                    assert (image<6).all() and image[goal[1],goal[0]]==5
                    memory=tuple(line.tobytes().decode() for line in SYMBOL[image])
                    x,y,_,_,fd,rd,fuel,health,_,_=map(int,states[s])
                    feats,cost=features(memory,(x,y),goal,fd,rd,fuel,health)
                    for a in np.flatnonzero(labels[s,:,0]>=0):
                        dx,dy=MOVES[a].value
                        qq=(x+dx,y+dy);t=int(dist[qq[1],qq[0]])
                        assert cost[a,0]<=t<=cost[a,1] and t<=200
                        nextfuel=100 if memory[qq[1]][qq[0]]=="F" else fuel-1
                        for key,val in zip(bags,(feats[a],cost[a],t,nextfuel,i,int(s),a)):
                            bags[key].append(val)
        tmp=path.with_suffix(".partial.npz")
        values={k:np.asarray(v,np.float32 if k in ("x","cost") else np.int16) for k,v in bags.items()}
        np.savez_compressed(tmp,**values);tmp.replace(path)
        print(lo,len(bags["target"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("start",type=int);p.add_argument("end",type=int);args=p.parse_args()
    assert args.start%100==args.end%100==0 and 0<=args.start<args.end<=6000
    collect(args.start,args.end)
