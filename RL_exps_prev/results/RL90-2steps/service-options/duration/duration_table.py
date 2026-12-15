from collections import Counter
from itertools import permutations
from pathlib import Path
import json,sys,hashlib
HERE=Path(__file__).resolve().parent
ARMS=("w9","one","two","four","eight","to_f","to_service")
def calc(stages,partial=False):
    records=[]
    for i in stages:
        folder=HERE/f"options-{i}"
        files=sorted(folder.glob("*.json"))
        if not partial:assert len(files)==100
        for p in files:records.append(json.loads(p.read_bytes()))
    rs=[r for r in records if r["event"]];counts={};pairs={};specific=[];where=[]
    for m in ARMS:
        c=Counter();ft=[];rt=[]
        for r in rs:
            t=r["trips"][r["chosen"][m]];f=t["first"]["F"];repair=t["repair_after_F"]
            c["success"]+=t["status"]=="SUCCESS";c["F"]+=f is not None;c["R"]+=t["first"]["R"] is not None;c["repair_after_F"]+=repair is not None
            c["steps"]+=t["steps"];c["overrides"]+=len(t["overrides"]);c[t["status"]]+=1
            if f is not None:ft.append(f-r["event"]["step"])
            if repair is not None:rt.append(repair-f)
        from statistics import median
        counts[m]=dict(counts=c,median_steps_to_F=median(ft) if ft else None,median_F_to_R=median(rt) if rt else None)
    for m,b in permutations(ARMS,2):
        w=[];l=[];c=Counter()
        for r in rs:
            x,y=[r["trips"][r["chosen"][k]] for k in (m,b)];wx=x["status"]=="SUCCESS";wy=y["status"]=="SUCCESS"
            d=[j+1 for j,(a,bb) in enumerate(zip(x["actions"],y["actions"])) if a!=bb]
            c["changed_routes"]+=bool(d);c["first_F_delta"]+=int(x["first"]["F"] is not None)-int(y["first"]["F"] is not None)
            c["R_after_F_delta"]+=int(x["repair_after_F"] is not None)-int(y["repair_after_F"] is not None)
            if wx and not wy:w.append(r["name"])
            if wy and not wx:l.append(r["name"])
            if (wx!=wy) and (m,b) in (("two","one"),("four","two"),("eight","four"),("to_f","eight"),("to_service","to_f")):
                where.append(dict(pair=[m,b],name=r["name"],start_step=r["event"]["step"]+1,first_actual_difference=d[0],distance_to_start=d[0]-r["event"]["step"],
                    success=[wx,wy],first_F=[x["first"]["F"],y["first"]["F"]],next_R=[x["repair_after_F"],y["repair_after_F"]],steps=[x["steps"],y["steps"]]))
        pairs[m+"|"+b]=dict(gains=w,losses=l,net=len(w)-len(l),counts=c)
    for r in rs:
        t={m:r["trips"][r["chosen"][m]] for m in ARMS}
        if len({x["status"]=="SUCCESS" for x in t.values()})<2:continue
        specific.append(dict(name=r["name"],geometry=r["geometry"],start_step=r["event"]["step"]+1,public=r["event"]["view"][5:9],
             values={m:dict(status=x["status"],first=x["first"],repair_after_F=x["repair_after_F"],steps=x["steps"],overrides=x["overrides"]) for m,x in t.items()}))
    return dict(maps=len(records),branches=len(rs),methods=counts,pairs=pairs,decisive=specific,adjacent_changes=where)
def main():
    mode=sys.argv[1];ids=range(104,114) if mode in ("train","partial") else range(114,118);z=calc(ids,mode=="partial")
    if mode!="partial":(HERE/(mode+"-duration.json")).write_text(json.dumps(z,separators=(",",":")),encoding="utf8")
    print(z["maps"],z["branches"],{k:y["counts"]["success"] for k,y in z["methods"].items()},z["adjacent_changes"][:2],flush=True)
if __name__=="__main__":main()
