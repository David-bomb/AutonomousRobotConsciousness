"""Выбирает ли ученик подтверждённую одноходовую поправку и попадает ли он в это состояние."""
from collections import Counter,defaultdict
from pathlib import Path
import torch
from frontier_data import FOLDER
from orientation37_transfer import PARENT
from protocol import HERE,course,digest,read
from second_policy_student import OUT as BANK
from teacher_fork_probe import choose_many,drive
from teacher_switch_span import OUT as LABELS
from train_policy_drift import network

OUT=HERE/"teacher-decision-occupancy"


def main():
    torch.set_num_threads(1)
    labels=read(LABELS/"result.json")
    roots={"source37":PARENT}
    roots.update({k:BANK/k/"models/warm/2048" for k in ("native","retain","oriented")})
    roots["online-oriented"]=HERE/"runs/grpo-g4-two-generation-oriented-2048-s95002-elite-transfer/65536"
    spec=dict(code=digest(Path(__file__)),single=digest(LABELS/"result.json"),train=digest(FOLDER/"train.json"),
              models={k:digest(f/"weights.pt") for k,f in roots.items()},
              design="For the 112 original training decision points where a single command from broad33 really let "
              "unchanged source37 finish, compare three second-generation pupils at exactly 2048 updates and the best "
              "online continuation of the rotated-winning-action pupil. From the actual identical prefix count next-action "
              "agreement and actual finish; separately re-drive one native unforced A episode per distinct parent and "
              "test whether the exact pre-action PUBLIC BlindView occurred on it, or the exact same command prefix "
              "recurred. Evaluate source37 as a negative control and separately report which actor originally generated "
              "the training prefix. A sample can verify local learning without being encountered by a free-running agent.")
    course.register(OUT/"registration.json",spec)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    nets={k:network(root/"weights.pt") for k,root in roots.items()}
    metrics={k:defaultdict(Counter) for k in nets}
    totals={k:Counter() for k in nets}
    files={}
    for tid,sha in labels["files"].items():
        if (HERE/"verified-target.json").exists(): return
        path=LABELS/"cases"/(tid+".json")
        assert digest(path)==sha
        points=[v for v in read(path)["cases"] if v["winner"]=="old" and v["first"]==1]
        if not points: continue
        row=tasks[tid]
        dst=OUT/"cases"/(tid+".json")
        if not dst.exists():
            rs={}
            for name,net in nets.items():
                cache={}
                free_views,free=drive(net,course.CourseRide(row),cache)
                seen=set(free_views)
                decisions=[]
                for p in points:
                    first=p["step"]
                    tape=p["winning"]["commands"]
                    sim=course.CourseRide(row)
                    for cmd in tape[:first]: assert not sim.step(int(cmd))[1]
                    view=sim.view()
                    choose_many(net,[view],cache)
                    selected=cache[view]
                    good=int(tape[first])
                    result=drive(net,sim,cache)[1]
                    if name=="source37":
                        assert result==p["trials"][0] and selected!=good
                        if p["source"]=="new": assert free["commands"][:first]==tape[:first]
                    decisions.append(dict(source=p["source"],step=first,helpful=good,chosen=selected,won=result["success"],
                                          saw=view in seen,same_prefix=free["commands"][:first]==tape[:first],
                                          forced_prefix_ride=result))
                rs[name]=dict(free=free,decisions=decisions)
            course.register(dst,dict(parent=tid,actors=rs))
        files[tid]=digest(dst)
        for name,v in read(dst)["actors"].items():
            totals[name].update(parents=1,free_wins=v["free"]["success"])
            for x in v["decisions"]:
                agree=x["helpful"]==x["chosen"]
                for group in ("all","source-"+x["source"]):
                    metrics[name][group].update(n=1,saw=x["saw"],same_prefix=x["same_prefix"],agreement=agree,
                                                finish=x["won"],agree_and_finish=agree and x["won"],saw_and_agree=agree and x["saw"])
    assert all(v["all"]["n"]==112 for v in metrics.values())
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),metrics=metrics,free=totals,files=files))
    print("Causal teacher decisions under forced and free occupancy",{k:dict(v["all"]) for k,v in metrics.items()},
          "unforced",{k:dict(v) for k,v in totals.items()},flush=True)


if __name__=="__main__": main()
