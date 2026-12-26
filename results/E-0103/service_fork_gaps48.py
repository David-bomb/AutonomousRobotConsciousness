"""Сколько финишей даёт первая подходящая замена при каждом пороге. Только измеренные поездки train."""
from pathlib import Path
import numpy as np
from service_nativefork48 import verified,OUT
from protocol import digest,course

def main():
    import torch
    torch.set_num_threads(1)
    z,(a,b,reward),eligible,alt=verified()
    idx=z["index"].numpy()
    prev=z["head"][:,615:619].argmax(1).numpy()
    a=a.numpy()
    n=np.arange(len(a))
    before=z["won"].numpy().astype(bool)
    after=reward.numpy()[n,alt]>0
    q=z["q"].numpy()
    gap=q.max(1)-q[n,alt]
    bands=(.05,.10,.20,.30,.50,1.,None)
    results={}
    for key,mask in dict(all=a>=0,turn=a==prev,straight=a!=prev).items():
        records=[]
        for threshold in bands:
            keep=mask if threshold is None else mask&(gap<=threshold)
            ids=eligible[keep[eligible]]
            first=ids[np.unique(idx[ids],return_index=True)[1]]
            assert len(first)==len(set(idx[ids]))
            for i in first:assert ids[idx[ids]==idx[i]].min()==i
            def values(v):
                return dict(n=len(v),gain=int(np.sum(~before[v]&after[v])),loss=int(np.sum(before[v]&~after[v])))
            records.append(dict(upper=threshold,positions=values(ids),first=values(first)))
        results[key]=records
    course.register(OUT/"gaps.json",dict(source=digest(OUT/"result.json"),driver=digest(Path(__file__)),results=results))
    print(results["turn"][1],results["turn"][-1])

if __name__=="__main__":main()
