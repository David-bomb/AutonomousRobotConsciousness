from pathlib import Path
import sys
import numpy as np
from common import HERE,rows,restore,read,write,sha
from features import build
def make(i):
    out=[];ids=[];keys=[];files={};geoids=[];start=0;named=None
    for j,r in enumerate(rows(i)):
        src=HERE/f"samples-{i}"/(r["name"]+".json");z=read(src);original=set(z["policies"]["w9"]["states"]);files[r["geometry"]]=sha(src)
        for h,e in z["observations"].items():
            x,gp,mask,leg,rev,q,named,n=build(restore(e["obs"]),tuple(e["old"]))
            y=np.isin(np.arange(8),e["truth"]);known=int(rev in e["truth"]) if rev>=0 else -1
            assert rev<0 or known==int(e["old"][0]==e["obs"][5]-1)
            out.append((x,gp,mask,leg,rev,q.astype(np.float32),y,h in original,n,e["own"],known))
            ids.append(r["geometry"]);keys.append(h)
    assert out and named is not None
    vals=dict(zip(("x","gp","mask","leg","reverse","q","y","native","worlds","own","reverse_label"),map(np.asarray,zip(*out))))
    vals.update(geo=np.array(ids,dtype="S64"),key=np.array(keys,dtype="S64"),named=np.array(named))
    p=HERE/f"features-{i}.npz";np.savez_compressed(p,**vals)
    write(HERE/f"features-{i}.json",dict(files=files,states=len(out),dim=vals["x"].shape[-1],sha=sha(p)))
    print("features",i,len(out),len(set(ids)),flush=True)
if __name__=="__main__":
    for s in sys.argv[1:]:make(int(s))
