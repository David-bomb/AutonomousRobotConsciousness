from common import HERE,FRESH,env,step,Status,legal,q9,write,split
from worlds import infer,rates,fastest,MODES
from collections import Counter
from time import perf_counter
import json
import numpy as np

def main():
    rows=[json.loads(l) for p in sorted(FRESH.glob("train-*.jsonl"))[:4] for l in p.read_bytes().splitlines()]
    counts=Counter();results=[]
    for r in sorted(rows,key=lambda row:row["geometry"]):
        if split(r["geometry"])!="train" or counts[r["tier"]]>=32:continue
        e=env(r);old=(None,None);t=0 if counts[r["tier"]]%2==0 else 3
        for _ in range(t):
            if e.status is not Status.RUNNING:break
            old=step(e,int(np.argmax(q9(e.view,old))))
        if e.status is not Status.RUNNING:continue
        v=e.view;allowed=legal(v)
        if len(allowed)<2:continue
        truth=fastest(r["grid"],v.position,(v.fuel,v.health),t%2);q=q9(v,old);own=int(np.argmax(q));scores={}
        for mode in MODES:
            start=perf_counter();vote,grad,st,_=infer(v,old,mode,96);elapsed=perf_counter()-start
            native,robust=rates(vote);time=vote[6:,1:]/np.maximum(vote[6:,:1],1)
            preference=.5*time[0]+.35*time[1]+.15*robust
            a=max(allowed,key=lambda b:(preference[b],native[b],q[b]))
            scores[mode]=dict(stats=st.tolist(),chosen=a,improvement=float(preference[a]-preference[own]),best_prob=float(time[0,a]),
                native_gain=float(native[a]-native[own]),seconds=elapsed,valid=float(vote[0,0]))
        results.append(dict(name=r["name"],geometry=r["geometry"],tier=r["tier"],step=t,allowed=allowed,stock=[v.fuel,v.health],
                     truthful=truth.tolist(),own=own,results=scores));counts[r["tier"]]+=1
        if len(results)%16==0:print("stratified",len(results),flush=True)
    write(HERE/"stratified-pilot.json",dict(budget=96,results=results,counts=counts))
    for mode in MODES:
        z=[r["results"][mode] for r in results];print(mode,len(results),"match",sum(r["stats"][6]>0 for r in z),
             "changes",sum(r["chosen"]!=c["own"] for r,c in zip(z,results)),"gap15",sum(r["improvement"]>.15 for r in z),
             "gap35",sum(r["improvement"]>.35 for r in z),"median",np.median([r["seconds"] for r in z]),flush=True)
if __name__=="__main__":main()
