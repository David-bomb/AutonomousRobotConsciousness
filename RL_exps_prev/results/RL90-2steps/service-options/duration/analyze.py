from collections import Counter,defaultdict
import numpy as np
from common import HERE,rows,read,write,sha
from fit import materialize
from model import value
from ledger import Ledger
from branches import ARMS
def split_cohorts(stages):
    groups={};aggregate=Counter();best=Counter()
    for i in stages:
        for row in rows(i):
            z=read(HERE/f"options-{i}"/(row["name"]+".json"));ev=z["event"]
            if not ev:continue
            v=ev["view"];df,dr,fuel,health=v[5:9];bridge=2*health-1>=2*df+dr
            r={m:z["trips"][k] for m,k in z["chosen"].items()};ok={m:t["status"]=="SUCCESS" for m,t in r.items()}
            best["maps"]+=1;best["all_same_terminal_label"]+=len(set(ok.values()))==1
            best["any_success"]+=any(ok.values());best["w9_success"]+=ok["w9"]
            best["longer_salvages_one"]+=not ok["one"] and any(ok[m] for m in ("two","four","eight","to_f"))
            best["longer_spoils_one"]+=ok["one"] and not all(ok[m] for m in ("two","four","eight","to_f"))
            cats=["all","slack≤1" if fuel-df<=1 else "slack2–3","near_R" if dr<=3 else "far_R","R_safe_bound" if bridge else "R_uncertain"]
            for group in cats:
                c=groups.setdefault(group,Counter());c["count"]+=1
                for m in ARMS:
                    c[m+"/success"]+=ok[m];c[m+"/F"]+=r[m]["first"]["F"] is not None;c[m+"/R_after_F"]+=r[m]["repair_after_F"] is not None
            l=Ledger(row);at=ev["step"];baseline=r["w9"];fdir={}
            for m in ("w9","one","two","four","eight","to_f"):
                t=r[m];indices=range(at,min(at+10,len(t["actions"])))
                _,states=l.replay(t["actions"][:min(at+10,len(t["actions"]))],indices,terminal=False)
                for j,s in states.items():
                    if any(k is not None and k<=j for k in [t["first"]["F"]]):break
                    key=f"{m}/step{j-at+1}";aggregate[key+"/observed"]+=1
                    aggregate[key+"/F_down"]+=s["next"][0]<s["gauge"][0];aggregate[key+"/R_down"]+=s["next"][1]<s["gauge"][1]
    return dict(groups=groups,subsequences=aggregate,oracle=best)
def compare_model():
    z=read(HERE/"choice.json");_,examples,_,_=materialize(range(114,118));heads=z["heads"];res={}
    for k,h in heads.items():
        pred=np.array([value(np.array(r["x"]),h) for r in examples]);target=np.array([r["y"] for r in examples]);w=np.array([r["weight"] for r in examples])
        chosen=pred>z["threshold"];sign=np.sign(target)
        res[k]=dict(states=len(w),weighted_mse=float(np.average((pred-target)**2,weights=w)),
            weighted_zero_mse=float(np.average(target**2,weights=w)),approved=int(chosen.sum()),
            positive=int((chosen&(sign>0)).sum()),negative=int((chosen&(sign<0)).sum()),null=int((chosen&(sign==0)).sum()),
            sign_total=[int((sign<0).sum()),int((sign==0).sum()),int((sign>0).sum())])
    inter=Counter()
    for i in range(114,118):
        for r in rows(i):
            rec=read(HERE/f"autonomous-{i}"/(r["name"]+".json"))
            for m in heads:
                t=rec["trips"][rec["chosen"][m]];f=t["first"]["F"];rp=t["first"]["R"]
                for j,*_ in t["overrides"]:
                    inter[m+"/all"]+=1
                    inter[m+"/after_F"]+=f is not None and j>=f
                    inter[m+"/after_R"]+=rp is not None and j>=rp
    return dict(held_fit_diagnostics=res,independent_autonomous_interventions=inter)
def main():
    out={k:split_cohorts(r) for k,r in (("train",range(104,114)),("internal",range(114,118)))}
    if (HERE/"choice.json").exists():out["model"]=compare_model()
    write(HERE/"mechanism.json",out);print("option mechanics",out["train"]["oracle"],out["internal"]["oracle"],flush=True)
if __name__=="__main__":main()
