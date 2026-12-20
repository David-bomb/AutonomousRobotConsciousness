from collections import Counter
import json
from pathlib import Path
from core108 import I,F,engine,digest,sha,read,check,bind

def main():
    data=read(I/"impact.json")
    evidence=read(I/"witness.json")
    records=read(I/"next.json")["inputs"]["side-passage-student"]
    e=engine(False)
    examples={}
    for k,i in (("grpo-g16-family28-s95003-leader-native-uniform",7),("llds-g16-early-scratch-control-s95002-leader-native-frontier",8)):
        entry=data["branches"][k]
        x=next(v for v in entry["items"] if v["group"]==i)
        path=F/"runs"/k
        cfg=read(path/next(iter(entry["budgets"]))/"config.json")["config"]
        v=(path/"groups.jsonl").read_bytes().splitlines(keepends=True)
        g=json.loads(v[i-1])
        grad=g["max_grad"]
        check(sha(v[i-1])==x["row_sha"] and x["accepted"] and x["loss_logged"] and x["all_zero_advantages"]
            and cfg.get("starts_per_batch",1)==1 and grad==x["max_grad_logged"] and (grad==0)==(entry["method"]=="grpo"),k)
        adv=e.obj.advantages([z["actual_return"] for z in g["rides"]],entry["method"],g["task"],{})
        check(not any(adv),"Advantages")
        t=e.torch.tensor([-1.01],requires_grad=True)
        loss,_=e.obj.token_loss(entry["method"],t,t.new_tensor([-1.]),t.new_tensor([0.]),t.new_tensor([1.]),1.)
        loss.backward()
        check((t.grad.item()==0)==(entry["method"]=="grpo"),"Derivative")
        examples[k]=dict(row=x,delta_updates=g["updates"]-json.loads(v[i-2])["updates"],illustration=dict(
            logp=-1.01,old_logp=-1.,weight=1.,advantage=0.,scale=1.,derivative=t.grad.item()))
    q=evidence["queue"]
    rows=[]
    for k,t in data["branches"].items():
        z=q.get(k,{})
        tier=1 if z.get("side") else 2 if z.get("witnesses703") or z.get("witnesses680") else 3 if k in q else 4
        rows.append(dict(tier=tier,branch=k,donor=t["donor"],kind=t["kind"],first=t["first_accepted"],
            recorded_cutoff=next((b for b,r in t["budgets"].items() if r["prefix"]==z.get("cut",{}).get("prefix")),None),
            service=len(z.get("service",[])),side=len(z.get("side",[])),side_draws=sum(records["exposure"][t] for t in z.get("side",[])),
            carriers680=len(z.get("witnesses680",[])),carriers703=len(z.get("witnesses703",[]))))
    rows.sort(key=lambda t:(t["tier"],-t["side_draws"],-t["carriers703"],t["branch"]))
    tally=Counter(r["tier"] for r in rows)
    check(len(rows)==214 and tally[1]==16 and sum(r["side_draws"] for r in rows)==16717 and
          all((r["tier"]<=3)==bool(r["recorded_cutoff"]) for r in rows),"Priorities")
    print(tally,[(k,v["delta_updates"],v["illustration"]["derivative"]) for k,v in examples.items()])
    bind(I/"priorities.json",dict(source=digest(Path(__file__)),files={k:digest(I/k) for k in ("witness.json","impact.json","next.json","prep.json")},
         tier_counts=tally,queue=rows,gradient_checks=examples,
         meaning="1 selected parents used by S38; 2 other chosen witnesses in 680/703; 3 scanned only in these cuts; 4 no link via those two scans. Not a directive to train all runs."))
if __name__=="__main__":main()
