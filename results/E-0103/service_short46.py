"""Измерить резервы диагоналей на исходных учебных траекториях 46."""
from collections import Counter
from pathlib import Path
import torch

from service_entry46 import OUT as RUNS,SOURCE
from service_diagonal_data import combine
from train_policy_drift import network
from teacher_fork_probe import drive
from frontier_data import FOLDER
from protocol import HERE,course,read,digest

OUT=HERE/"short46"

def shorten(row,orig,net):
    x=course.CourseRide(row)
    y=course.CourseRide(row)
    def step(env,a,stations):
        p=env.view().position
        _,end=env.step(a)
        v=env.view()
        if p!=v.position and v.window[1][1] in "FR":stations.append(v.position)
        return end
    raw=[]
    alt=[]
    commands=orig["commands"]
    saved=i=0
    while i<len(commands):
        assert x.view().position==y.view().position
        a=int(commands[i])
        d=combine(y.view(),a,int(commands[i+1])) if i+1<len(commands) else None
        assert step(x,a,raw)==(i+1==len(commands))
        i+=1
        if d is not None:
            assert step(x,int(commands[i]),raw)==(i+1==len(commands))
            i+=1
            saved+=1
        terminal=step(y,a if d is None else d,alt)
        assert not terminal or i==len(commands)
        assert x.view().position==y.view().position
    assert raw==alt and x.record()==orig
    if terminal:
        new=y.record()
        assert new["steps"]+saved==orig["steps"]
    else:
        assert saved and not orig["success"]
        _,new=drive(net,y,{})
    extra=new["steps"]+saved-orig["steps"]
    assert extra>=0 and new["actual_return"]+1.e-9>=orig["actual_return"]
    assert new["services"].startswith(orig["services"])
    return new,saved,extra

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"native/result.json")
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert digest(RUNS/"registration.json")==base["registration"] and read(RUNS/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        rewriter=digest(HERE/"service_diagonal_data.py"),suffix=digest(HERE/"teacher_fork_probe.py"),baseline=digest(RUNS/"native/result.json"),
        design="Only train, no search. Substitute actual orthogonal pairs by legal single diagonals preserving every reached station and final position. On exhaustion of a losing tape continue any remaining episode with the unmodified greedy network. Measure cost separately from RL. No evaluation interventions."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"native"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    net=network(actor)
    hashes={}
    total=Counter()
    for start in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=rows[start:start+20]
        if not path.exists():
            data={}
            for row in part:
                rec=original[row["name"]]
                alt,n,m=shorten(row,rec,net)
                data[row["task_id"]]=dict(shorter=alt,saved=n,extra=m)
            course.register(path,data)
        records=read(path)
        hashes[path.name]=digest(path)
        assert len(records)==len(part)
        for row in part:
            rec=original[row["name"]]
            z=records[row["task_id"]]
            alt,n,m=z["shorter"],z["saved"],z["extra"]
            total.update(maps=1,raw=rec["steps"],commands=alt["steps"],saved=n,with_pair=int(n>0),suffix=m,baseline=rec["success"],
                shorter_wins=int(n>0 and rec["success"]),saved_wins=n*rec["success"],new=alt["success"]-rec["success"],
                initial_diagonals=sum(c in "4567" for c in rec["commands"]),old_return=rec["actual_return"],new_return=alt["actual_return"])
        if start%200==0:print(start,dict(total),flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),total=total,files=hashes))
    print(dict(total),flush=True)

if __name__=="__main__":main()
