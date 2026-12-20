"""Какие решения меняют исход при почти равных оценках Navigator. Только train."""
from pathlib import Path
from collections import Counter
import numpy as np
from protocol import HERE,course,read,digest
from service_near47 import OUT as BANK, inputs
from service_sight47 import OUT as SIGHT
from policy_impl import MOVES

def main():
    rows,tapes,z,allowed=inputs()
    s=read(BANK/"result.json")
    assert s["data"]==digest(BANK/"returns.npy")
    assert read(SIGHT/"result.json")["values"]==digest(SIGHT/"memory.npy")
    y=np.load(SIGHT/"memory.npy",allow_pickle=False)
    r=np.load(BANK/"returns.npy",allow_pickle=False)
    q=z["q"]
    dv=np.asarray([m.value for m in MOVES])
    unit=dv/np.linalg.norm(dv,axis=1,keepdims=True)
    offsets=4+dv[:,0]+3*dv[:,1]
    obs=z["head"][:,552:615].reshape(-1,9,7).argmax(-1)[:,offsets]
    prev=z["head"][:,615:624].argmax(1)
    dot=np.rint(np.arccos(np.clip(unit@unit.T,-1,1))*4/np.pi).astype(int)
    now=z["head"][:,546:548]@unit.T
    gap=q.max(1,keepdims=True)-q
    won=z["won"]>0
    results={}
    for t in (.01,.025,.05,.1,.25):
        i,b=np.nonzero(allowed & (gap<=t))
        a=z["action"][i]
        j=prev[i]
        p=j<8
        forward=dot[j.clip(max=7),b]-dot[j.clip(max=7),a]
        assert np.all((j==8)==(z["step"][i]==0))
        groups={}
        for label,mask in {"gain":~won[i]&(r[i,b]>0),"failed":~won[i]&(r[i,b]==0),
                           "lose":won[i]&(r[i,b]==0),"keep":won[i]&(r[i,b]>0)}.items():
            def n(m):
                return int((m&mask).sum())
            def compare(v):
                return [n(v>1.e-6),n(v< -1.e-6)]
            groups[label]=dict(n=int(mask.sum()),parents=len(set(z["index"][i[mask]])),first=n(~p),to_diagonal=compare((b>=4).astype(int)-(a>=4)),
                toward_goal=compare(now[i,b]-now[i,a]),turn_more=compare(forward*p),
                edge_unknown=compare(y[i,b,4]-y[i,a,4]),unknown_two=compare(y[i,b,0]-y[i,a,0]),
                floor_two=compare(y[i,b,6]-y[i,a,6]),from_service=n(obs[i,a]>=5),to_service=n(obs[i,b]>=5),
                from_wall=n(obs[i,a]==1),to_wall=n(obs[i,b]==1),
                min_step=int(z["step"][i[mask]].min()),median_step=float(np.median(z["step"][i[mask]])))
        results[str(t)]=groups
    out=HERE/"near47-analysis/result.json"
    course.register(out,dict(code=digest(Path(__file__)),bank=digest(BANK/"result.json"),values=digest(SIGHT/"result.json"),
        design="All unique prefix decisions with an alternative in each margin. Compare that alternative with reference command; counts [greater,less] exclude ties. Repeat across thresholds, not disjoint. No labels from outside train.",groups=results))
    for label,v in results["0.025"].items():print(label,v,flush=True)

if __name__=="__main__":main()
