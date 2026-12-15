"""Собрать по одной проверенной учебной развилке на всех 771 картах с физической лентой."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import torch
from frontier_data import FOLDER,shape
from observed_side_passages import OUT as MAPS, levels
from orientation37_sources import OUT as NATIVE
from orientation37_transfer import PARENT
from protocol import HERE, SEED, course,digest,read
from remaining_native_rollouts import BANK, OUT as ADD
from retry_candidates import rides
from reverse_native_expansion import OUT as EXPANSION
from reverse_unreached_exploration import OUT as BOTH
from side_passage_transfer_probe import OUT as PROBE, at_choice
from teacher_fork_probe import drive
from train_policy_drift import network

OUT=HERE/"side-passage-native-decisions"


def inventory():
    winners={t:q["record"] for t,q in read(BANK/"result.json")["best"].items()}
    winners.update({t:q["record"] for t,q in read(ADD/"result.json")["new"].items()})
    certified=read(EXPANSION/"data.json")
    paired=read(BOTH/"result.json")
    for t in certified["selected"]:
        f=BOTH/"cases"/(t+".json")
        assert digest(f)==paired["cases"][t] and t not in winners
        d=read(f)
        direct=[r for r in d["forward"] if r["success"]]
        inverse=[r["native"] for r in d["inverse"] if r["native"] and r["native"]["success"]]
        winners[t]=min(direct or inverse,key=lambda r:(r["steps"],r["commands"]))
    assert len(winners)==certified["coverage"]["maps"]==771
    return winners


def main():
    torch.set_num_threads(1)
    sample=read(PROBE/"result.json")
    assert sample["expand"]
    pilot=sample["splits"]["train"]["cases"]
    profile=read(NATIVE/"result.json")["for37"]["train"]
    sources=(BANK/"result.json",ADD/"result.json",EXPANSION/"data.json",BOTH/"result.json")
    spec=dict(driver=digest(Path(__file__)),collection=digest(PROBE/"result.json"),train=digest(FOLDER/"train.json"),
              archive={f.parent.name:digest(f) for f in sources},maps=digest(MAPS/"registration.json"),
              native=digest(NATIVE/"result.json"),actor=digest(PARENT/"weights.pt"),
              design="Expand the predeclared one-command experiment to all 771 native train parents with certified "
              "witnesses. Keep the 240 completed pilot decisions, evaluate the other 531 separately. Physically "
              "re-create a tight map from the same existing witness, preserving source and goal, stocks, reachable "
              "service sites. At the first differing actor command with genuinely identical physical prefix use only "
              "the tight action ONCE on the original simulator and finish with the same dev37 greedy single-view actor. "
              "Save helpful and harmful substitutions plus ties and every genuine terminal. No action label comes "
              "from a computed route, inference-time filter or hidden resource. Positive targets are only the actions "
              "leading to an actual success on the ORIGINAL layout, from exact original observations. Exclude augmented "
              "geometries colliding with any allowed holdout using shape hashes. Consider a matched preparation on "
              "native inputs only if total >=45 beneficial parents in >=6 families, >=15 of these outside pilot, "
              "and >=8 protective original winning actions are available. No stage, held or development labels.")
    course.register(OUT/"registration.json",spec)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    forbidden={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    bases={}
    for name,sha in profile.items():
        file=NATIVE/"train"/name
        assert digest(file)==sha
        bases.update({r["name"]:r for r in read(file)})
    net=network(PARENT/"weights.pt")
    stats=defaultdict(Counter)
    files={}
    families=Counter()
    for t,w in sorted(inventory().items()):
        if (HERE/"verified-target.json").exists():
            return
        row=tasks[t]
        group="pilot" if t in pilot else "extension"
        base=bases[row["name"]]
        dst=OUT/"cases"/(t+".json")
        if not dst.exists():
            if t in pilot:
                file=PROBE/"train"/(t+".json")
                assert digest(file)==pilot[t]
                d=read(file)
                previous=MAPS/"train"/(t+".json")
                assert digest(previous)==d["source"]
                lv=read(previous)["levels"]
                assert lv["native"]["greedy"]==base and lv["native"]["witness"]==w
                tight=lv["tight"]
                candidate=d["alternatives"].get("1")
                i=d["step"]
            else:
                lv=levels(row,w)
                tight=lv["tight"]
                if tight["row"]["geometry"] in forbidden:
                    course.register(dst,dict(parent=t,collision=True))
                    continue
                narrow=rides(net,[tight["row"]],0.,SEED)[0]
                tight["greedy"]=narrow
                i,env=at_choice(dict(row=row,greedy=base),tight)
                candidate=None
                if i is not None:
                    cache={}
                    assert drive(net,deepcopy(env),cache)[1]==base
                    cmd=int(narrow["commands"][i])
                    candidate=env.record() if env.step(cmd)[1] else drive(net,env,cache)[1]
            assert tight["row"]["geometry"] not in forbidden
            data=dict(parent=t,family=row["family"],group=group,collision=False,original=base,narrow=tight["greedy"],
                      narrow_geometry=tight["row"]["geometry"],feasible=[row["feasible_length"],tight["row"]["feasible_length"]],
                      step=i,counterfactual=candidate)
            if candidate is not None:
                assert i is not None and candidate["name"]==base["name"] and candidate["commands"][:i]==base["commands"][:i]
                assert candidate["commands"][i]==tight["greedy"]["commands"][i]!=base["commands"][i]
            course.register(dst,data)
        data=read(dst)
        files[t]=digest(dst)
        if data["collision"]:
            stats[group]["excluded"]+=1
            continue
        a=data["original"]
        b=data["counterfactual"]
        helpful=bool(b and b["success"] and not a["success"])
        protective=bool(b and not b["success"] and a["success"])
        for k in (group,"all",row["family"]):
            c=stats[k]
            c.update(maps=1,choices=b is not None,original=a["success"],helpful=helpful,protective=protective,
                     matched_shortest=data["feasible"][0]==data["feasible"][1],
                     confirmed_native_commands=(b["steps"]-data["step"] if b else 0))
        if helpful:
            families[row["family"]]+=1
    eligible=(stats["all"]["helpful"]>=45 and len(families)>=6 and stats["extension"]["helpful"]>=15
              and stats["all"]["protective"]>=8)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),stats=stats,families=families,
                    cases=files,eligible=eligible))
    print("New true native first-action corrections",dict(stats["pilot"]),dict(stats["extension"]),dict(families),eligible,flush=True)


if __name__=="__main__":
    main()
