"""Separate physical file equality, tensor storage equality and string sharing after resume."""
from collections import Counter
import io
from pathlib import Path
import sys
import zipfile
from runtime106 import ROOT, digest
from generations import encode, read, require, sha, bind


def intern_strings(value):
    # Rebuild the same container types and insertion order, interning equal string values locally.
    if isinstance(value,str):
        return sys.intern(value)
    if type(value) is list:
        return [intern_strings(x) for x in value]
    if type(value) is tuple:
        return tuple(intern_strings(x) for x in value)
    if type(value) is dict:
        return {intern_strings(k):intern_strings(x) for k,x in value.items()}
    return value


def extract(branch,key):
    path=branch[key.encode()]
    require(digest(path/"receipt.json")==key,"Receipt")
    rec=read(path/"receipt.json")
    body=(path/"state.pt").read_bytes()
    require(sha(body)==rec["file"],"File")
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        components={k:sha(z.read(k)) for k in z.namelist()}
    return rec,body,components


def main():
    import torch
    torch.set_num_threads(1)
    proof=read(ROOT/"verification.json")
    require(proof["exact_all_recorded_states"] and proof["exact_groups"],"Need pair")
    folders=[{p.read_bytes():p.parent for p in (ROOT/label/"generations").glob("*/COMMIT")} for label in "AB"]
    keys=proof["heads"]
    results=[]
    changes=Counter()
    while any(keys):
        (a,p,pa),(b,q,pb)=[extract(d,k) for k,d in zip(keys,folders,strict=True)]
        require(a["seq"]==b["seq"] and a["parts"]==b["parts"] and a["end"]==b["end"],"Not a pair")
        require(pa.keys()==pb.keys(),"Different members")
        diffs=sorted(k for k in pa if pa[k]!=pb[k])
        changes.update(diffs)
        require(not set(diffs)-{"archive/.data/serialization_id","archive/data.pkl"},"Different raw tensor payload")
        info=dict(seq=a["seq"],state=[a["file"],b["file"]],changed_members=diffs,storage_count=sum(
              k.startswith("archive/data/") for k in pa))
        if p!=q:
            x,y=[torch.load(io.BytesIO(body),map_location="cpu",weights_only=True) for body in (p,q)]
            require(x["queue"]==y["queue"],"Non-identical logical queues")
            require(encode(x["queue"])!=encode(y["queue"]),"Expected a raw queue representation difference")
            for z in (x,y):
                z["queue"]=intern_strings(z["queue"])
            require(encode(x)==encode(y),"Normalization did not remove container differences")
            info["after_queue_string_interning"]=sha(encode(x))
        results.append(info)
        keys=[a["parent"],b["parent"]]
    require(len(results)==proof["generations"],"Short prefix")
    changed=sorted(i["seq"] for i in results if i["state"][0]!=i["state"][1])
    summary=dict(script=digest(Path(__file__)),verification=digest(ROOT/"verification.json"),
        exact_raw=len(results)-len(changed),different_raw=len(changed),first=changed[0] if changed else None,
        changed_members=changes,all_storage_bytes_equal=True,after_interning_queue_strings_equal=True,
        observations=list(reversed(results)))
    bind(ROOT/"serialization.json",summary)
    print("Different container",len(changed),"of",len(results),changes)


if __name__=="__main__":
    main()
