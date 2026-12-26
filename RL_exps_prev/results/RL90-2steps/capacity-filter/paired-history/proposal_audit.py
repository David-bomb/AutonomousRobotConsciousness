"""Replay every supplied training proposal and then reproduce the exact fixed pair gate."""
from collections import Counter,defaultdict
import time
from pair_common import HERE,EXTERNAL,ANCESTOR,base,q9,read,write,sha,snapshot
from paired import original,assess,MODES

def main():
    assert sha(EXTERNAL)=="261aca6f1025d01d9e295870e1cc1cbc72df8ed5efe40473a3ab74a6184569df"
    rows=read(EXTERNAL);ref=read(ANCESTOR/"external-effects.json")["events"]
    assert len(rows)==912 and len({x["geometry"] for x in rows})==632
    summary=Counter();methods=defaultdict(Counter);manifest=[];start=time.perf_counter()
    for d in rows:
        assert d["split"]=="train";p=HERE/"proposal-records"/(d["id"]+".json")
        if not p.exists():
            v,pair=base.proposals.unpack(d["obs"]);own=int(q9(v,pair).argmax());proposal=original(v,pair,own)
            alt=int(proposal[0]) if proposal is not None else None
            data=assess(v,pair,own);r=dict(id=d["id"],geometry=d["geometry"],recorded=[d["own"],d["alternative"]],recomputed=[own,alt],
                margin=float(proposal[1]) if proposal is not None else None,fields=data["fields"] if data else None,
                truth=int(d["actual_alternative"]=="SUCCESS")-int(d["actual_parent"]=="SUCCESS"),reference=d["id"] in ref)
            write(p,r)
        r=read(p);manifest.append([r["id"],sha(p)]);summary["all"]+=1;summary["own_match"]+=r["recorded"][0]==r["recomputed"][0]
        summary["alternative_match"]+=r["recorded"][1]==r["recomputed"][1];summary["both_match"]+=r["recorded"]==r["recomputed"]
        summary["gate_domain_match"]+=(r["fields"] is not None)==r["reference"];summary["applicable"]+=r["fields"] is not None
        if r["fields"]:
            for m,z in r["fields"].items():
                c=methods[m];a=z["selected"]!=r["recorded"][0];value=int(a)*r["truth"]
                c["world_support"]+=z["worlds"]>0;c["accepted"]+=a;c["rescues"]+=value>0;c["losses"]+=value<0
                c["prior_terminal_prediction_matches"]+=r["reference"] and value==ref[r["id"]]["returns"][m]
        if len(manifest)%100==0:print("proposals",len(manifest),summary,flush=True)
    result=dict(counts=summary,methods=methods,source=sha(EXTERNAL),rows=manifest)
    dest=HERE/"proposal-audit.json"
    if dest.exists():
        previous=read(dest)
        assert all(previous[k]==v for k,v in result.items())
    else:
        write(dest,dict(**result,seconds=time.perf_counter()-start))
    print("full source proposals",summary,dict(methods),flush=True)
if __name__=="__main__":main()
