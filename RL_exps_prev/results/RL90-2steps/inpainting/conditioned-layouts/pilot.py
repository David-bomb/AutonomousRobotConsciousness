"""Training-only measurement of exact matches, runtime and chain-score disagreements."""
from common import HERE,FRESH,read,write,env,step,Status,q9,legal,split,snapshot
from worlds import infer,rates,MODES
from collections import Counter
from time import perf_counter
import json
import numpy as np

def main(n=80,budget=96):
    pool=[json.loads(l) for l in (FRESH/"train-000.jsonl").read_bytes().splitlines()]
    cases=[];counter={m:Counter() for m in MODES}
    for row in pool:
        if len(cases)>=n:break
        if split(row["geometry"])!="train":continue
        e=env(row);old=(None,None)
        for t in range(4):
            if e.status is not Status.RUNNING:break
            v=e.view;q=q9(v,old);own=int(q.argmax())
            if t in (0,3) and len(legal(v))>=2:
                entry=dict(name=row["name"],geometry=row["geometry"],step=t,gauge=[v.fuel_distance,v.repair_distance],previous=old,wave9=own,results={})
                for mode in MODES:
                    start=perf_counter();votes,gradient,st,worlds=infer(v,old,mode,budget,save=True);elapsed=perf_counter()-start
                    r0,rr=rates(votes);c=counter[mode];c["states"]+=1;c["proposals"]+=st[0];c["distinct"]+=st[2];c["exact"]+=st[6]
                    c["any"]+=st[6]>0;c["two"]+=st[6]>=2;c["four"]+=st[6]>=4;c["native_votes"]+=votes[0,0]>0
                    aa=max(legal(v),key=lambda a:(rr[a],q[a]));c["disagree"]+=aa!=own;c["gap25"]+=rr[aa]-rr[own]>=.25
                    entry["results"][mode]=dict(stats=st.tolist(),vote=votes.tolist(),gradient=gradient.tolist(),seconds=elapsed,
                        sample=["/".join(row.tobytes().decode() for row in b) if b.any() else None for b in worlds])
                cases.append(entry)
                if len(cases)%10==0:print("pilot states",len(cases),flush=True)
            old=step(e,own)
    write(HERE/"pilot.json",dict(budget=budget,counts={m:{x:int(v) for x,v in z.items()} for m,z in counter.items()},cases=cases))
    print("pilot",counter,flush=True)
if __name__=="__main__":main()
