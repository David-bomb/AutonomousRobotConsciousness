"""Map-weighted calibration, decisions and paired outcomes from existing dev trips."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE/"runs"
FAMILIES=("baffles","caverns","chambers","estuaries","hubs","islands","mazes","rings","terraces","trees")


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def dev(path):
    records=read(path)
    assert len(records)==len({r["name"] for r in records})==100
    return {r["name"]:r for r in records}


def calibration(records,lo,hi):
    confusion=np.zeros((10,10))
    bins=np.zeros((5,3))
    nll=brier=acc=0.
    n=0
    for row in records:
        ids=row["prob_ids"][lo:hi]
        if not ids:
            continue
        n+=1
        p=np.asarray(row["probabilities"])[ids]
        y=FAMILIES.index(row["family"])
        pred=p.argmax(axis=1)
        conf=p.max(axis=1)
        confusion[y]+=np.bincount(pred,minlength=10)/len(pred)
        truth=np.zeros(10)
        truth[y]=1
        acc+=(pred==y).mean()
        brier+=np.square(p-truth).sum(axis=1).mean()
        nll-=np.log(np.clip(p[:,y],1e-12,1)).mean()
        codes=np.minimum((conf*5).astype(int),4)
        for k in range(5):
            keep=codes==k
            bins[k]+=[keep.mean(),conf[keep].sum()/len(conf),
                      (pred[keep]==y).sum()/len(conf)]
    reli=[]
    for k,(mass,sum_conf,correct) in enumerate(bins):
        reli.append(dict(lower=k/5,upper=(k+1)/5,map_mass=mass/n,
                         confidence=sum_conf/mass if mass else None,accuracy=correct/mass if mass else None))
    return dict(maps=n,accuracy=acc/n,nll=nll/n,brier=brier/n,
                ece=float(np.abs(bins[:,1]-bins[:,2]).sum()/n),
                confusion=confusion.tolist(),reliability=reli)


def summarize(g):
    stats={}
    for fam in [*FAMILIES,"all","other"]:
        group=[r for r in g if r["family"]==fam or fam=="all" or (fam=="other" and r["family"]!="baffles")]
        steps=sum(r["steps"] for r in group)
        admitted=sum(r["admit"].count("1") for r in group)
        switches=[sum(a!=b for a,b in zip(r["admit"],r["admit"][1:])) for r in group]
        changes=[sum(a!=b for a,b in zip(r["moves"],r["base_moves"])) for r in group]
        stats[fam]=dict(n=len(group),success=sum(r["success"] for r in group),steps=steps,admitted_steps=admitted,
                        admitted_cases=sum("1" in r["admit"] for r in group),transitions=sum(switches),
                        switching_maps=sum(v>0 for v in switches),
                        changed_steps=sum(changes),changed_cases=sum(v>0 for v in changes),
                        disputed_steps=sum(sum(a!=b for a,b in zip(r["base_moves"],r["proposed_moves"])) for r in group))
    return stats


def compare(first,second):
    assert first.keys()==second.keys()
    return dict(wins=[n for n in second if second[n]["success"]>first[n]["success"]],
                losses=[n for n in second if second[n]["success"]<first[n]["success"]],
                changed_traces=[n for n in second if second[n]["moves"]!=first[n]["moves"]])


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    selection=json.loads((RUNS/"H12/selected.json").read_text())
    teacher=json.loads((RUNS/"H11-r1/selected.json").read_text())
    assert digest(RUNS/"H12/frozen.pt")==selection["weights"]
    assert digest(RUNS/"H11-r1/teacher.pt")==teacher["weights"]
    files=dict(initial="H10/initial.jsonl",tau70="H11-r1/tau-70.jsonl",tau90="H11-r1/tau-90.jsonl",
               teacher=f"H11-r1/tau-{round(teacher['threshold']*100)}.jsonl",
               rl=f"H12/rl-{selection['update']:02}.jsonl",off="H13/off.jsonl",label="H13/label.jsonl")
    stages={k:dev(RUNS/v) for k,v in files.items()}
    for n,r in stages["initial"].items():
        assert (r["moves"],r["status"])==(stages["off"][n]["moves"],stages["off"][n]["status"])
    det={k:summarize(list(rows.values())) for k,rows in stages.items()}
    cal={}
    for name in ("teacher","rl","off"):
        records=list(stages[name].values())
        cal[name]={title:calibration(records,lo,hi) for title,lo,hi in
                   (("all",0,None),("early",0,4),("middle",4,16),("late",16,None))}
    pairs={a+"_to_"+b:compare(stages[a],stages[b]) for a,b in
           (("off","teacher"),("teacher","rl"),("off","rl"),("rl","label"),("off","label"))}
    report=dict(classes=FAMILIES,teacher=teacher,rl=selection,counts=det,calibration=cal,pairs=pairs)
    (HERE/"analysis.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Teacher",teacher,"RL",selection)
    for k,v in det.items():
        print(k,v["all"]["success"],v["baffles"]["success"],v["other"]["admitted_cases"],v["other"]["admitted_steps"])
    for k,v in pairs.items():
        print(k,v["wins"],v["losses"],len(v["changed_traces"]))
    print("RL accuracy",[(tag,c["accuracy"],c["maps"]) for tag,c in cal["rl"].items()])
    paths=[*HERE.glob("*.py"),*HERE.glob("*.md"),HERE/"analysis.json",*[p for p in RUNS.rglob("*") if p.is_file()]]
    manifest={p.relative_to(HERE).as_posix():digest(p) for p in sorted(paths)}
    deps=[HERE.parent/"barriers/structures.py",HERE.parent/"barriers/policy_impl.py",
          HERE.parents[1]/"E-0020/itinerary/policy_impl.py",HERE.parents[1]/"E-0018/policy.py"]
    for p in deps:
        manifest[p.relative_to(HERE.parents[1]).as_posix()]=digest(p)
    (HERE/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

