"""Verify the independently assigned final L and all registered dev rankings before LR07."""
from pathlib import Path
import hashlib
import json
import torch

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
RUN=BR/"runs"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]
def main():
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    assert sha(dev)=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    cases=[r["name"] for r in rows(dev)]
    traces={}
    selected={}
    logs={}
    for phase in ("LR00","LR04-W","LR04-L","LR06-W","LR06-L"):
        folder=RUN/phase
        scores=rows(folder/"scores.jsonl");pairs=[]
        for r in scores:
            tag=r["tag"];file=folder/(tag+".jsonl");data=rows(file)
            assert [v["name"] for v in data]==cases and len(data)==100
            assert sum(v["success"] for v in data)==r["success"]
            assert sum(v["steps"] for v in data if v["success"])==r["win_steps"]
            assert all(len(v["moves"])==v["steps"] and v["success"]==(v["status"]=="SUCCESS") for v in data)
            traces[phase+"/"+tag]=data;logs[phase+"/"+tag]=sha(file)
            rank=int(tag.split("-")[-1]) if phase!="LR00" else 0
            pairs.append(((r["success"],-r["win_steps"],(rank if phase.startswith("LR04") else -rank)),tag))
        if phase=="LR00":
            assert len(scores)==1
            continue
        assert len(scores)==3
        rank,tag=max(pairs);n=int(tag.split("-")[-1]);s=read(folder/"selection.json")
        assert rank[0]==s["success"]
        if phase.startswith("LR06"):
            assert n==s["update"]
            assert s["sha"]==sha(folder/"frozen.pt")==sha(RUN/("LR05t-"+phase[-1])/(tag+".pt"))
        else:
            assert n==round(100*s["threshold"]) and s["sha"]==sha(folder/"selected.pt")
            m=torch.load(folder/"selected.pt",weights_only=True,map_location="cpu")
            assert abs(float(m["threshold"])-s["threshold"])<1e-6
        selected[phase]=dict(tag=tag,sha256=s["sha"],score=s["success"])
    choices=["LR00/original",*["LR04-"+a+"/gate-060" for a in ("W","L")],
            *[phase+"/"+r["tag"] for phase,r in selected.items()]]
    pairs={}
    for a,b in [(choices[0],choices[3]),(choices[0],choices[4]),(choices[1],choices[2]),(choices[3],choices[4]),
                (choices[3],choices[5]),(choices[4],choices[6]),(choices[5],choices[6])]:
        z=list(zip(traces[a],traces[b]))
        pairs[a+" -> "+b]=dict(gain=sum(u["success"]<v["success"] for u,v in z),loss=sum(u["success"]>v["success"] for u,v in z),
                               changed=sum(u["moves"]!=v["moves"] for u,v in z))
    names=["results/E-0089/roads89.py","results/E-0018/policy.py",
           *["results/E-0078/"+k+".py" for k in ("mass_policy","guard_base","route_base","direction_base","service_expert")]]
    pins=read(RUN/"LR06-L/pins.json")["code"]
    canon={p.replace("\\","/"):val for p,val in pins.items()}
    for n in names:assert canon[n]==sha(ROOT/n)
    w=RUN/"LR06-L/frozen.pt"
    weight_name=w.relative_to(ROOT).as_posix()
    inputs={n:canon[n] for n in names}
    inputs[weight_name]=selected["LR06-L"]["sha256"]
    ref="runs/LR06-L/"+selected["LR06-L"]["tag"]+".jsonl"
    result=dict(experiment=BR.name,run="LR07",module="roads89.py",weights="runs/LR06-L/frozen.pt",
                weights_sha256=sha(w),reference=ref,reference_sha256=sha(BR/ref),dev_sha256=sha(dev),runtime=inputs,
                runner_sha256=sha(HERE/"replay_pinned.py"),selected=selected,all_dev_tables=logs,paired=pairs,
                scores={k:sum(r["success"] for r in rr) for k,rr in traces.items()})
    with (HERE/"LR07-pins.json").open("x",encoding="utf-8") as file:json.dump(result,file,indent=2)
    print(json.dumps({k:result[k] for k in ("weights_sha256","reference","selected","paired")}))
if __name__=="__main__":
    main()
