"""Run matched calibrations only after the cutoff and common ablations have been recorded."""
import json
from banks import HERE,save
from evaluate import trip,summary
from banks import bank
from learn import targets
from model import predict,VARIANTS
from runtime_local import np
def select():
    modes=["none","old","true","inv","rank"]
    raw=np.load(HERE/"cal-features.npz")
    y=targets(raw);r=np.arange(len(y));mask=raw["mask"];own=raw["own"];gap=raw["none"][:,:,1]
    out={}
    for m in modes:
        x=(np.load(HERE/"cal-rank.npz")["rank"] if m=="rank" else raw[m])
        q=predict(m,x,mask);scores={}
        for variant,(th,good,pen) in VARIANTS.items():
            mix=.9 if variant=="risk" else .2 if variant=="opt" else .65
            guide=q[:,:,0]*mix+q[:,:,1]*(1-mix);z=guide+pen*gap;b=np.where(mask,z,-100).argmax(1)
            edit=(z[r,b]-z[r,own]>=th)&(guide[r,b]>=good)
            b=np.where(edit,b,own);delta=y[r,b]-y[r,own]
            # Losing a feasible route costs more than a longer feasible first leg.
            counts=[int((delta[:,0]>0).sum()),int((delta[:,0]<0).sum()),
                    int((delta[:,1]>0).sum()),int((delta[:,1]<0).sum()),int(edit.sum())]
            gain,loss,op_plus,op_minus,edited=counts
            score=gain-2*loss+.12*(op_plus-op_minus)-.015*edited
            scores[variant]=dict(counts=counts,score=score)
        eligible=[v for v in VARIANTS if v!="mid"]
        best=max(eligible,key=lambda k:(scores[k]["score"],-scores[k]["counts"][4]))
        out[m]=dict(common="mid",extra=best,scores=scores)
    return out
def main():
    plan=select();save(HERE/"calibration-menu.json",plan)
    names=[m+"-"+v for m,info in plan.items() for v in ("mid",info["extra"])]
    print("Arms",names,flush=True)
    refs={r["geometry"]:r["runs"]["parent"] for r in map(json.loads,(HERE/"cal-parent.jsonl").read_bytes().splitlines())}
    rows=bank("cal");rows.sort(key=lambda r:(r["name"].split("-")[-1],r["tier"],r["name"]))
    dest=HERE/"cal-candidates.jsonl";results=[]
    if dest.exists():results=list(map(json.loads,dest.read_bytes().splitlines()))
    seen={i["geometry"] for i in results}
    with dest.open("a",encoding="utf8") as f:
        for r in rows:
            if r["geometry"] in seen:continue
            row=trip(r,names,refs[r["geometry"]]);results.append(row)
            f.write(json.dumps(row,separators=(",",":"))+"\n");f.flush()
            if len(results)%10==0:print(len(results),[(n,c["rescued"],c["lost"]) for n,c in summary(results).items()],flush=True)
    save(HERE/"cal-candidates.summary.json",summary(results))
if __name__=="__main__":main()
