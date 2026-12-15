"""Fresh training-only multi-action terminal calibration under a shared, unchanged W9 continuation."""
from common import HERE,FRESH,env,step,Status,legal,q9,snapshot,split,read,write,sha
from collections import Counter
import hashlib
import json
import numpy as np

def main():
    pool=[]
    for f in sorted(FRESH.glob("train-*.jsonl")):
        for line in f.read_bytes().splitlines():
            r=json.loads(line)
            if split(r["geometry"])=="train":
                key=hashlib.sha256(("inpaint-returns|"+r["geometry"]).encode()).hexdigest()
                pool.append((key,r))
    count=Counter();chosen=[]
    for key,r in sorted(pool,key=lambda x:x[0]):
        tier=r["tier"]
        if count[tier]>=64:continue
        out=HERE/"terminal"/(r["name"]+".json")
        if not out.exists():
            e=env(r);prefix="";prior=(None,None);t=(0,0,0,2,3,5)[int(key[:8],16)%6]
            for _ in range(t):
                if e.status is not Status.RUNNING:break
                a=int(np.argmax(q9(e.view,prior)));prefix+=str(a);prior=step(e,a)
            v=e.view
            if e.status is not Status.RUNNING or len(legal(v))<2 or max(v.fuel,v.health)>=95:continue
            if min(v.fuel-v.fuel_distance,2*v.health-v.repair_distance)>11:continue
            q=np.asarray(q9(v,prior));own=int(np.argmax(q));branches={}
            for a in legal(v):
                e.reset();old=(None,None)
                for char in prefix:old=step(e,int(char))
                assert old==prior and e.view==v
                seq=list(prefix)+[str(a)];old=step(e,a)
                while e.status is Status.RUNNING:
                    nxt=int(np.argmax(q9(e.view,old)));seq.append(str(nxt));old=step(e,nxt)
                branches[str(a)]=dict(actions="".join(seq),outcome=e.status.name,end=[e.position,e.fuel,e.health],steps=e.steps)
            write(out,dict(name=r["name"],geometry=r["geometry"],tier=tier,row=r,view=snapshot(v),previous=prior,
                  prefix=prefix,baseline=own,legal=legal(v),scores=[float(z) if np.isfinite(z) else -1e12 for z in q],branches=branches))
        chosen.append([r["name"],r["geometry"],sha(out)]);count[tier]+=1
        if len(chosen)%20==0:print("terminal states",len(chosen),dict(count),flush=True)
        if len(chosen)==256:break
    write(HERE/"terminal-manifest.json",dict(records=chosen,tiers=count));print("complete",len(chosen),flush=True)
if __name__=="__main__":main()
