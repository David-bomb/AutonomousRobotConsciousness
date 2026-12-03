"""Coordinate optimization of the transition weights inside every message update."""
from common import HERE,read,write,restore,sha
from graph import args,masses
import hashlib
import numpy as np
import time

def main():
    selected=[]
    for name,geometry,split,_,_ in read(HERE/"examples.json")["records"]:
        if split!="train":continue
        obj=read(HERE/"observations"/(name+".json"))
        for t,snap,pr,y in obj["samples"]:
            if not any(1<=d<=32 for d in snap[5:7]) or sum(v!=-9 for v in y[0])<2:continue
            key=hashlib.sha256(f"edge-objective|{geometry}|{t}".encode()).digest()
            selected.append((key,snap,pr,y))
    selected=sorted(selected,key=lambda t:t[0])[:1600]
    public=[args(restore(v),p) for _,v,p,_ in selected]
    truth=np.array([y for *_,y in selected])
    valid=(truth!=-9);down=(truth==1);many=(valid.sum(axis=-1)>1)&down.any(axis=-1)
    memo={}
    def loss(theta):
        key=tuple(np.round(theta,4))
        if key in memo:return memo[key]
        out=np.stack([masses(v,theta) for v in public])
        scale=np.maximum(out.max(axis=-1,keepdims=True),1e-50)
        prob=np.power(out/scale+.008,.65)*valid
        hit=(prob*down).sum(axis=-1)/np.maximum(prob.sum(axis=-1),1e-90)
        score=float(-np.log(np.maximum(hit[many],1e-30)).mean());memo[key]=score
        return score
    zero=np.zeros(7);best=zero.copy();history=[dict(theta=zero.tolist(),loss=loss(zero))]
    # Fixed order and bounds. Start alternatives reflect two different strengths of an unknown-cell prior.
    for seed in ([0,-1.3,-.35,-.05,-.35,0,0],[-.3,-2.2,-.45,-.1,-.55,0,0]):
        if loss(np.array(seed))<loss(best):best=np.array(seed,dtype=float)
    for step in (1.0,.4):
        for j in (1,2,3,0,4,5,6):
            trial=[best.copy() for _ in range(3)]
            trial[1][j]=max(-5,trial[1][j]-step);trial[2][j]=min(2,trial[2][j]+step)
            best=min(trial,key=loss)
            history.append(dict(coordinate=j,step=step,theta=best.tolist(),loss=loss(best)))
            print(len(memo),round(loss(best),5),best.round(2).tolist(),flush=True)
    write(HERE/"edges.json",dict(theta=best.tolist(),history=history,evaluations=len(memo),samples=len(selected),
          target_readings=int(many.sum()),train_manifest=sha(HERE/"examples.json"),
          selection_sha=hashlib.sha256(b"".join(r[0] for r in selected)).hexdigest()))
if __name__=="__main__":main()
