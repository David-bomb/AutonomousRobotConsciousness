"""После какого несовпадения в собственной учебной записи сеть сама доедет до цели?"""
from collections import Counter,defaultdict
from pathlib import Path
import torch
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from native_loss_order import SOURCE, LEADER
from teacher_fork_probe import choose_many
from train_policy_drift import network
from decision_difference import OUT as OBS

OUT=HERE/"decision-release"


@torch.inference_mode()
def examine(net,rows,diag):
    cache={}
    views={}
    labels={}
    for row in rows:
        tid=row["task_id"]
        demo=read(HERE/"turn-decisions/cases"/(tid+".json"))["commands"]
        assert "train" in row["name"] and diag[tid]["raw"]["label"]=="raw-01"
        env=course.CourseRide(row)
        vs=[]
        for i,a in enumerate(demo):
            vs.append(env.view())
            assert env.step(int(a))[1]==(i+1==len(demo))
        assert env.record()["success"]
        views[tid]=vs
        labels[tid]=dict(demo=demo,trials=[],family=row["family"])
    choose_many(net,[v for vs in views.values() for v in vs],cache)
    for tid,vs in views.items():
        rec=labels[tid]
        rec["positions"]=[i for i,v in enumerate(vs) if cache[v]!=int(rec["demo"][i])]
        assert rec["positions"][0]==diag[tid]["raw"]["index"]
        rec["predicted"]="".join(str(cache[v]) for v in vs)
    rows={r["task_id"]:r for r in rows}
    keys=list(rows)
    while keys:
        sims={}
        ends={}
        for tid in keys:
            rec=labels[tid]
            offset=rec["positions"][len(rec["trials"])]
            env=course.CourseRide(rows[tid])
            for i,a in enumerate(rec["demo"][:offset+1]):
                assert env.view()==views[tid][i]
                done=env.step(int(a))[1]
                if done:assert i==offset
            sims[tid]=env
            ends[tid]=done
        active=[k for k in keys if not ends[k]]
        while active:
            vs=[sims[k].view() for k in active]
            choose_many(net,vs,cache)
            active=[k for k,v in zip(active,vs,strict=True) if not sims[k].step(cache[v])[1]]
        again=[]
        for tid in keys:
            rec=labels[tid]
            result=sims[tid].record()
            rec["trials"].append(result)
            if result["success"]:
                rec["required"]=rec["positions"][:len(rec["trials"])]
            else:
                assert len(rec["trials"])<len(rec["positions"])
                again.append(tid)
        keys=again
    return labels


def main():
    torch.set_num_threads(1)
    diag=read(OBS/"result.json")["cases"]
    spec=dict(code=digest(Path(__file__)),actor=digest(LEADER/"weights.pt"),source=digest(SOURCE/"result.json"),
        train=digest(FOLDER/"train.json"),diagnostic=digest(OBS/"result.json"),device="cpu",
        design="On the 356 native training parents with a successful tape and a failing frozen greedy 39, evaluate successive releases immediately after each action differing from 39. All earlier differences on the tape are retained. Stop at first successful greedy completion. Record all trials. No action advice during evaluation or use of hidden state for the choice of release times. This does not claim global minimality over other paths or edits.")
    course.register(OUT/"registration.json",spec)
    selected=[r for r in read(FOLDER/"train.json")["native"] if diag.get(r["task_id"],{}).get("raw",{}).get("label")=="raw-01"]
    assert len(selected)==356
    net=network(LEADER/"weights.pt")
    counts=Counter()
    families=defaultdict(Counter)
    files={}
    for i in range(0,len(selected),16):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{i:04d}.json"
        rows=selected[i:i+16]
        if not path.exists():course.register(path,examine(net,rows,diag))
        data=read(path)
        assert set(data)=={row["task_id"] for row in rows}
        files[path.name]=digest(path)
        for tid,rec in data.items():
            n=len(rec["required"])
            assert n==len(rec["trials"]) and rec["trials"][-1]["success"] and not any(x["success"] for x in rec["trials"][:-1])
            counts.update(maps=1,full=sum(x["steps"] for x in rec["trials"]),trials=n,total=len(rec["positions"]),
                suffix=sum(x["steps"]-index-1 for index,x in zip(rec["required"],rec["trials"],strict=True)),
                chosen_suffix=rec["trials"][-1]["steps"]-1-rec["required"][-1])
            for k in ("all",rec["family"]):families[k][str(n) if n<=4 else "5+"]+=1
        print(i,dict(counts),flush=True)
    assert counts["maps"]==356
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,histogram=families,files=files))
    print(dict(families["all"]),flush=True)


if __name__=="__main__":main()
