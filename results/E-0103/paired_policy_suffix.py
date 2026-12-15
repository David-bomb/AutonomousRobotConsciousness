"""Когда помогает смена двух обученных политик в наблюдаемой точке их расхождения."""
from collections import Counter, defaultdict
from pathlib import Path
import torch

from achieved34_train import OUT as NEW
from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from leader_frontier import ACTOR, OUT as OLD
from policy_impl import Navigator
from protocol import HERE, course, digest, read
from teacher_fork_probe import choose_many

OUT=HERE/"paired-policy-suffix"
PARENTS={"old":ACTOR,"new":PARENT}


@torch.inference_mode()
def branches(alternate,row,base):
    env=course.CourseRide(row)
    first={}
    for t,cmd in enumerate(base["commands"]):
        view=env.view()
        first.setdefault(view,t)
        assert env.step(int(cmd))[1]==(t+1==base["steps"])
    assert env.record()==base
    cache={}
    choose_many(alternate,list(first),cache)
    diff=[t for v,t in first.items() if cache[v]!=int(base["commands"][t])]
    if not diff: return []
    chosen=sorted({diff[0],diff[len(diff)//2],diff[-1]})
    forks=[course.CourseRide(row) for _ in chosen]
    for env,t in zip(forks,chosen,strict=True):
        for cmd in base["commands"][:t]: assert not env.step(int(cmd))[1]
    active=list(range(len(forks)))
    while active:
        views=[forks[i].view() for i in active]
        choose_many(alternate,views,cache)
        active=[i for i,v in zip(active,views,strict=True) if not forks[i].step(cache[v])[1]]
    cases=[]
    for env,t in zip(forks,chosen,strict=True):
        r=env.record()
        assert r["commands"][:t]==base["commands"][:t] and r["commands"][t]!=base["commands"][t]
        cases.append(dict(step=t,source_action=int(base["commands"][t]),alternative=int(r["commands"][t]),record=r))
    return cases


def main():
    torch.set_num_threads(1)
    old=read(OLD/"calibration-result.json")
    new=read(NEW/"result.json")
    train={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    assert len(train)==960 and new["totals"]["gained"]>=20 and new["totals"]["lost"]>=20
    weights={k:digest(f/"weights.pt") for k,f in PARENTS.items()}
    spec=dict(driver=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),old=digest(OLD/"calibration-result.json"),
              new=digest(NEW/"result.json"),weights=weights,
              design="On all 960 native training starts use each policy's actual complete greedy ride as reference. Among distinct public views where its first chosen action disagrees with the other frozen policy, select first/middle/last in order of first occurrence. Replay real prefix from A with unaltered stocks and memory. Switch all remaining actions to the other blind greedy policy until native termination. Record both possible outcomes and full native action tapes in both directions. No switch rule or teacher ensemble at dev.",
              rule="If at least 40 distinct decision points on at least 20 parents across four families admit a finishing alternative after the source failed, compare matched single-network training on one donor and on successful teacher actions at the observed disagreements. Also report how many starts neither actor could finish directly became physically solved by a switch.")
    course.register(OUT/"registration.json",spec)
    nets={}
    for k,parent in PARENTS.items():
        net=Navigator().eval()
        net.load_state_dict(torch.load(parent/"weights.pt",map_location="cpu",weights_only=True)["state"])
        nets[k]=net
    stats=defaultdict(Counter)
    fam=Counter()
    solved={}
    useful_parents=set()
    files={}
    for tid,row in sorted(train.items()):
        if (HERE/"verified-target.json").exists(): return
        f0=OLD/"calibration"/(tid+".json")
        f1=NEW/"cases"/(tid+".json")
        assert digest(f0)==old["labels"][tid]["tape"] and digest(f1)==new["labels"][tid]["tape"]
        sources={"old":read(f0)["greedy"],"new":read(f1)["greedy"]}
        path=OUT/"cases"/(tid+".json")
        if not path.exists():
            course.register(path,dict(task=tid,old=branches(nets["new"],row,sources["old"]),
                                      new=branches(nets["old"],row,sources["new"])))
        result=read(path)
        files[tid]=digest(path)
        base_wins=any(v["success"] for v in sources.values())
        for k,r in sources.items():
            c=stats[k]
            choices=result[k]
            better=0
            c.update(maps=1,baseline_wins=r["success"],points=len(choices))
            for fork in choices:
                switched=fork["record"]
                assert switched["name"]==r["name"] and fork["source_action"]!=fork["alternative"]
                gain=int(switched["success"] and not r["success"])
                better+=gain
                c.update(commands=switched["steps"],prefix_commands=fork["step"],improved_points=gain,
                         lost_points=int(r["success"] and not switched["success"]))
                if gain:
                    fam[row["family"]]+=1
                    useful_parents.add(tid)
                if switched["success"] and not base_wins and (tid not in solved or switched["steps"]<solved[tid]["record"]["steps"]):
                    solved[tid]=dict(base=k,step=fork["step"],record=switched)
            c["improved_parents"]+=int(better>0)
    # Count distinct observation contexts across the two reference trajectories of each map.
    distinct=0
    for tid in useful_parents:
        case=read(OUT/"cases"/(tid+".json"))
        views=set()
        for k,root in (("old",OLD/"calibration"),("new",NEW/"cases")):
            base=read(root/(tid+".json"))["greedy"]
            if base["success"]: continue
            js={item["step"] for item in case[k] if item["record"]["success"]}
            if not js: continue
            env=course.CourseRide(train[tid])
            for t,cmd in enumerate(base["commands"]):
                if t in js: views.add(env.view())
                if t==max(js): break
                assert not env.step(int(cmd))[1]
        distinct+=len(views)
    gate=distinct>=40 and len(useful_parents)>=20 and len(fam)>=4
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),stats=stats,distinct=distinct,
                         useful_parents=len(useful_parents),families=fam,new_to_both_greedy=solved,eligible=gate,cases=files))
    print("Paired native teacher suffixes",dict(stats),"distinct",distinct,"new to both",len(solved),"eligible",gate,flush=True)


if __name__=="__main__":
    main()
