"""После выбора модели: жадные поездки на 960 исходных учебных картах, отдельно для тупиков и сервиса."""
from collections import defaultdict, Counter
from pathlib import Path
import sys
import torch

from frontier_data import FOLDER
from protocol import HERE, course, digest, read, SEED
from retry_candidates import rides
from train_policy_drift import network
from native_loss_order import SOURCE
from service_stuck_profile import OUT as TRAPS

OUT=HERE/"service-followup"
CONTROL="iter-expanded"


def load():
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(set(x["task_id"] for x in rows))==960 and all("train" in x["name"] for x in rows)
    first=read(TRAPS/"result.json")["cases"]
    ref=read(SOURCE/"result.json")["cases"]
    labels={}
    for x in rows:
        k=x["task_id"]
        path=SOURCE/"cases"/(k+".json")
        assert ref[k]==digest(path)
        v=read(path)["base"]
        kind="optional" if x["shortest"]<=min(x["fuel"],2*x["health"]) else ("on_path" if x["shortest"]==x["feasible_length"] else "detour")
        tag="old_win" if v["success"] else ("old_leaf" if k in first and first[k]["visible_degree"]==1 else "other_loss")
        labels[k]=(kind,tag)
    assert Counter(z[1] for z in labels.values())==Counter(old_win=301,old_leaf=213,other_loss=446)
    return rows,labels


def inspect(x,rec):
    env=course.CourseRide(x)
    prev=None
    seen=set()
    loop=None
    for i,c in enumerate(rec["commands"]):
        v=env.view()
        if loop is None and v in seen:
            loop="stationary" if prev==v else "moving"
        seen.add(v)
        prev=v
        _,done=env.step(int(c))
        assert done==(i+1==len(rec["commands"]))
    assert env.record()==rec and (not rec["success"] or not loop)
    return dict(n=1,wins=rec["success"],services=int(bool(rec["services"])),
                hits=rec["bumps"],commands=rec["steps"],diagonals=sum(int(a)>=4 for a in rec["commands"]),
                stalled=int(loop=="stationary"),moving=int(loop=="moving"),rewards=rec["actual_return"])


@torch.inference_mode()
def measure(tag,folder,rows,labels):
    key=OUT/tag
    path=folder/"weights.pt"
    s=read(folder/"summary.json")
    assert s["weights"]==digest(path)
    registration=dict(code=digest(Path(__file__)),net=folder.relative_to(HERE).as_posix(),weights=s["weights"],
        old=digest(SOURCE/"result.json"),train=digest(FOLDER/"train.json"),traps=digest(TRAPS/"result.json"),
        phase="post-training only, no selection",device="cpu",mode="native greedy",budget=16384)
    course.register(key/"registration.json",registration)
    if (key/"result.json").exists():
        return read(key/"result.json")
    net=network(path)
    stats=defaultdict(Counter)
    receipts={}
    for start in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists(): return None
        part=rows[start:start+20]
        tape=key/f"{start:04d}.json"
        if not tape.exists(): course.register(tape,rides(net,part,0.,SEED))
        receipts[tape.name]=digest(tape)
        for x,t in zip(part,read(tape),strict=True):
            obs=inspect(x,t)
            for name in ("all",*labels[x["task_id"]]):
                stats[name].update(obs)
    assert stats["all"]["n"]==960
    result=dict(files=receipts,registration=digest(key/"registration.json"),dev=s["dev"],stage=s["stage"],train=stats)
    course.register(key/"result.json",result)
    return result


def main():
    torch.set_num_threads(1)
    rows,labels=load()
    for tag in sys.argv[1:]:
        assert tag==CONTROL or tag.startswith(("svtime-","diagonal-","leaves-"))
        assert "/" not in tag and chr(92) not in tag
        folder=HERE/"runs"/f"grpo-g4-{tag}-s{SEED}-elite-transfer"/"16384"
        s=measure(tag,folder,rows,labels)
        if s is None:return
        t=s["train"]
        print(tag,s["dev"],s["stage"],t["all"],{k:t[k]["wins"] for k in ("old_win","old_leaf","on_path","detour")},flush=True)


if __name__=="__main__":
    main()
