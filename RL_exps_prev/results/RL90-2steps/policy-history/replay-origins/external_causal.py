"""Score the independent published training interventions, keeping both original actions fixed."""
from collections import Counter
from common import HERE,EXTERNAL,proposals,read,write,sha,w9
from evidence import MODES,eligible,estimate,summary
from history import Footprint

def main():
    src=EXTERNAL
    assert sha(src)=="261aca6f1025d01d9e295870e1cc1cbc72df8ed5efe40473a3ab74a6184569df"
    data=read(src);assert len(data)==912 and len({r["geometry"] for r in data})==632
    records=[];counts=Counter()
    for d in data:
        assert d["split"]=="train";v,pair=proposals.unpack(d["obs"]);a=d["own"];b=d["alternative"]
        p=HERE/"external"/(d["id"]+".json")
        if not p.exists():
            z=dict(id=d["id"],geometry=d["geometry"],step=d["step"],own=a,alternative=b,
                   target=int(d["actual_alternative"]=="SUCCESS")-int(d["actual_parent"]=="SUCCESS"),summaries={})
            if eligible(v,pair) and max(v.fuel,v.health)<84:
                foot=Footprint(v);lower=max(1,(foot.target.bit_count()-9+4)//5)
                if any(foot.unrestricted(s,t) for s in foot.cells for t in range(lower,7) if max(v.fuel+t,v.health+t//2)<84):
                    assert w9(v,pair)==a
                    e=estimate(v,pair);z["evidence"]=e
                    for kind in MODES:
                        features,n,ph=summary(e,kind)
                        z["summaries"][kind]=dict(values=features.tolist(),support=n,phases=ph)
            write(p,z)
        z=read(p);records.append([d["id"],sha(p)]);counts["all"]+=1;counts["decisive"]+=z["target"]!=0
        if z["summaries"]:
            counts["applicable"]+=1;counts["applicable_decisive"]+=z["target"]!=0
            counts["applicable_true_time_beyond_six"]+=z["step"]>6
            for kind,s in z["summaries"].items():counts[kind+"_supported"]+=s["support"]>0
        if len(records)%100==0:print("external training",len(records),counts,flush=True)
    write(HERE/"external-summary.json",dict(source=str(src),source_sha=sha(src),counts=counts,files=records))
if __name__=="__main__":main()
