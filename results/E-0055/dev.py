import argparse
import multiprocessing
from engine import HERE,OLD,RUNS,base,c,collect,log,read,save,setup,sha,torch


def main(phase,workers):
    out=RUNS/phase
    out.mkdir(parents=True,exist_ok=False)
    if phase=="RV00":
        source=out/"initial.pt"
        torch.save(base.initial().state_dict(),source)
    else:
        n=read(HERE/"budget.json")["N"]
        source=RUNS/("RV02"+phase[-1])/f"u-{n:04}"/"actor.pt"
    save(out/"inputs.json",dict(weight=str(source.relative_to(HERE)),sha256=sha(source),dev=c.BANKS["dev"][1]))
    data=c.bank("dev")
    ref=c.reference()
    rows=[]
    with multiprocessing.get_context("spawn").Pool(workers,initializer=setup,initargs=("dev",)) as pool:
        for r,_ in pool.imap(collect,[(name,source,None,0.) for name in data]):
            log(out/"episodes.jsonl",r)
            rows.append(r)
    exact=sum(all(ref[r["name"]][k]==r[k] for k in ("moves","status","steps","refuels","repairs")) for r in rows)
    save(out/"summary.json",dict(success=sum(r["success"] for r in rows),n=len(rows),exact_g05=exact,
         episodes=sha(out/"episodes.jsonl"),weights=sha(source)))
    if phase=="RV00" and exact!=100:
        raise ValueError("Baseline mismatch")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("RV00","RV03A","RV03R"))
    p.add_argument("--workers",type=int,choices=(2,3),default=2)
    a=p.parse_args()
    main(a.phase,a.workers)
