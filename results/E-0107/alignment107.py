"""Count paired sample identities and conditional matches from committed draw tapes."""
from pathlib import Path
import numpy as np
from core107 import H,digest,sha,read,check,bind
from fitting107 import SITES,LATER,W_NAMES,A_NAMES,bank,registered

def catalog(key,codes):
    _,_,edges=bank(key,arrays=False)
    rows=read(H/"banks"/key/"ids.json")
    encode=lambda v:codes.setdefault(v,len(codes))
    # A match in a parent/goal does not guarantee identical past memory on two different paths.
    base=np.array([(encode(family),encode(parent),encode(tid),i) for tid,parent,family in rows for i in range(8)],dtype=np.int32)
    data=np.repeat(base,np.diff(edges),axis=0)
    return np.column_stack((data,np.arange(edges[-1],dtype=np.int32)-np.repeat(edges[:-1],np.diff(edges)))).astype(np.int32)

def indices(label,step,gate):
    branch=gate["branches"][label]
    home=H/"runs"/label/"generations"
    files={f.read_bytes().decode():f.parent for f in home.glob("*/COMMIT") if f.stat().st_size==64}
    receipt=branch["budgets"][str(step)]
    key=receipt["key"]
    parts=[]
    while key:
        root=files[key]
        check(digest(root/"receipt.json")==key,"Receipt")
        rec=read(root/"receipt.json")
        raw=(root/"draws.bin").read_bytes()
        check(sha(raw)==rec["draws"],"Draws")
        parts.append(raw)
        key=rec["parent"]
    raw=b"".join(reversed(parts))
    check(sha(raw)==receipt["draws"],"Prefix")
    idx=np.frombuffer(raw,dtype="<i8").reshape(-1,96)
    check(len(idx)==step-branch["start"],"Length")
    return idx

def overlap(left,right):
    n=len(left)
    matches=np.ones(n,dtype=bool)
    stats={"slots":n}
    for i,k in enumerate(("family","parent","task","orientation","time")):
        matches&=left[:,i]==right[:,i]
        stats[k]=int(matches.sum())
    return stats

def panels(labels,gate,catalogs,step):
    output={}
    stats={}
    for label in labels:
        n=label.split("-")[1]
        nat=catalogs["native-"+n]
        idx=indices(label,step,gate)
        novel=label.startswith("A")
        keys=idx[:,:48].ravel() if novel else idx.ravel()
        output[label]={"native":nat[keys]}
        if novel:
            goal=catalogs["goal-"+label.split("-")[2]]
            output[label]["goal"]=goal[idx[:,48:].ravel()-len(nat)]
        stats[label]={}
        for kind,v in output[label].items():
            tasks,counts=np.unique(v[:,2],return_counts=True)
            stats[label][kind]=dict(tasks=len(tasks),slots=len(v),min_samples=int(counts.min()),
                max_samples=int(counts.max()),distinct_parents=len(np.unique(v[:,1])))
    names=[("W-old","W-new")] if labels==W_NAMES else [
           ("A-old-old","A-old-new"),("A-new-old","A-new-new"),("A-old-old","A-new-old"),("A-old-new","A-new-new")]
    paired={x+" vs "+y:{k:overlap(v,output[y][k]) for k,v in output[x].items()} for x,y in names}
    return dict(observed=stats,overlap=paired)

def main(stage):
    reg=registered()
    gate=read(H/(stage+"-checked.json"))
    check(gate["verified"] and reg==gate["registration"],"Stage")
    proof=read(H/"sampling.json")
    check(proof["registration"]==reg and proof["code"]==digest(H/"sampling107.py"),"Original loaders")
    label="W-old" if stage=="W" else "A-old-old"
    for b,h in proof["trace"][label]["predicted_cumulative_index_hashes"].items():
        check(gate["branches"][label]["budgets"][b]["draws"]==h,"Historical permutation")
    codes={}
    catalogs={k:catalog(k,codes) for k in read(H/"packed.json")["banks"] if stage=="A" or k.startswith("native")}
    steps=[8192] if stage=="W" else [24576,32768]
    summary={s:panels(W_NAMES if stage=="W" else A_NAMES,gate,catalogs,s) for s in steps}
    result=dict(by=digest(Path(__file__)),stage=stage,original=label,matching_expected_indices=True,gate=digest(H/(stage+"-checked.json")),
         comparisons=summary,definition="Cumulative conditions within each row. Same time index need not imply the same path or memory.")
    bind(H/(stage+"-alignment.json"),result)
    print(summary[steps[0]]["overlap"])

if __name__=="__main__":
    import sys
    main(sys.argv[1])
