"""Найти ходы из собственных полных успешных поездок, которые меняют исход при одном и том же продолжении."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import median
import torch

from frontier_data import FOLDER
from orientation37_sources import OUT as NATIVE
from orientation37_transfer import PARENT
from protocol import HERE,course,digest,read
from side_passage_native_decisions import OUT as WIDTH,inventory
from teacher_fork_probe import choose_many
from train_policy_drift import network

OUT=HERE/"full-native-release"


@torch.inference_mode()
def trace(net,row,witness,base):
    env=course.CourseRide(row)
    prefix=witness["commands"]
    views=[]
    for i,cmd in enumerate(prefix,1):
        views.append(env.view())
        assert env.step(int(cmd))[1]==(i==len(prefix))
    assert env.record()==witness and witness["success"]
    cache={}
    choose_many(net,views,cache)
    env=course.CourseRide(row)
    active={}
    branches={0:base}
    changes=[]
    for i,(v,cmd) in enumerate(zip(views,prefix,strict=True),1):
        assert env.view()==v
        end=env.step(int(cmd))[1]
        if cache[v]!=int(cmd):
            changes.append(i)
            if end:
                branches[i]=env.record()
            else:
                active[i]=deepcopy(env)
    live=list(active)
    while live:
        current=[active[i].view() for i in live]
        choose_many(net,current,cache)
        remaining=[]
        for i,v in zip(live,current,strict=True):
            if active[i].step(cache[v])[1]:
                branches[i]=active[i].record()
            else:
                remaining.append(i)
        live=remaining
    before=0
    forks=[]
    prior_good=0
    for j,k in enumerate(changes):
        a,b=branches[before],branches[k]
        assert a["commands"][:k-1]==b["commands"][:k-1]==prefix[:k-1]
        assert int(a["commands"][k-1])==cache[views[k-1]]
        assert a["commands"][k-1]!=b["commands"][k-1]==prefix[k-1]
        if a["success"]!=b["success"]:
            forks.append(dict(step=k-1,before=before,after=k,earlier_off_policy=j,
                              helpful=bool(b["success"]),winner=b["commands"][k-1] if b["success"] else a["commands"][k-1],
                              losing=a["commands"][k-1] if b["success"] else b["commands"][k-1]))
            prior_good+=1 if b["success"] else -1
        before=k
    assert branches[before]==witness and prior_good==1-int(base["success"])
    return dict(changes=changes,branches=branches,forks=forks)


def main():
    torch.set_num_threads(1)
    winners=inventory()
    assert read(WIDTH/"result.json")["stats"]["all"]["helpful"]==70 and len(winners)==771
    spec=dict(driver=digest(Path(__file__)),archive=digest(WIDTH/"registration.json"),side_result=digest(WIDTH/"result.json"),
              train=digest(FOLDER/"train.json"),source=digest(PARENT/"weights.pt"),native=digest(NATIVE/"result.json"),
              older_release=digest(HERE/"achieved-prefix-release/result.json"),parents=sorted(winners),
              design="For all 771 actually completed native training maps use the fixed complete A-to-B own witness "
              "from the certified bank. From EVERY prefix hand control to source37's ordinary greedy policy until "
              "native termination. If the witness uses the same next action as source37, the preceding branch is "
              "physically identical and is reused. Otherwise re-drive from the precise simulator snapshot including "
              "real memory and stocks. Adjacent prefixes that change success isolate exactly one action; distinguish "
              "helpful positive and protective negative outcomes, preserving all ties. Count how many earlier "
              "non-greedy commands were needed to see the decision, especially zero and one. Unlike the old 442 "
              "hindsight prefixes, every final witness here finishes original B. On each failed parent positive "
              "minus negative transitions must equal one; on each successful parent zero. No synthetic action, "
              "oracle, validation target or state reconstruction from hidden data. Consider controlled native "
              "preparation only if helpful decisions occur on >=300 previously missed parents and >=25 can rescue "
              "with at most one earlier non-greedy move, with >=8 families and >=40 protective examples. "
              "Report simulations separately from new online optimization.")
    course.register(OUT/"registration.json",spec)
    net=network(PARENT/"weights.pt")
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    bases={}
    for name,h in read(NATIVE/"result.json")["for37"]["train"].items():
        f=NATIVE/"train"/name
        assert digest(f)==h
        bases.update({r["name"]:r for r in read(f)})
    counts=defaultdict(Counter)
    family=Counter()
    depths=[]
    files={}
    for tid,w in sorted(winners.items()):
        if (HERE/"verified-target.json").exists():
            return
        row=tasks[tid]
        base=bases[row["name"]]
        dst=OUT/"cases"/(tid+".json")
        if not dst.exists():
            course.register(dst,dict(parent=tid,family=row["family"],**trace(net,row,w,base)))
        d=read(dst)
        files[tid]=digest(dst)
        changes=d["changes"]
        branches=d["branches"]
        assert branches["0"]==base and branches[str(changes[-1] if changes else 0)]==w
        up=[c for c in d["forks"] if c["helpful"]]
        down=len(d["forks"])-len(up)
        assert len(up)-down==1-int(base["success"])
        earliest=min((c["earlier_off_policy"] for c in up),default=None)
        if not base["success"]:
            assert earliest is not None
            depths.append(earliest)
            family[row["family"]]+=1
        physical=sum(v["steps"]-int(k) for k,v in branches.items() if k!="0")
        for kind in ("all",row["family"]):
            c=counts[kind]
            c.update(maps=1,won=base["success"],missed=not base["success"],handoffs=w["steps"]+1,
                     simulations=len(changes),post_handoff_commands=physical,helpful=len(up),protective=down,
                     original_disagreement_zero=(not base["success"] and earliest==0),
                     original_disagreement_at_most_one=(not base["success"] and earliest<=1),
                     maps_with_helpful=bool(up),maps_with_protective=down>0)
    c=counts["all"]
    eligible=c["missed"]>=300 and c["original_disagreement_at_most_one"]>=25 and len(family)>=8 and c["protective"]>=40
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,files=files,
                    median_prior_non_greedy_commands=median(depths),eligible=eligible))
    print("All-prefix causal actions on native true completed routes",dict(c),median(depths),eligible,flush=True)


if __name__=="__main__":
    main()
