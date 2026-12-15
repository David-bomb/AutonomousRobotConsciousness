"""Отделить выученные команды на развилках от переноса на свободные поездки по другим картам."""
from collections import Counter, defaultdict
from pathlib import Path
import torch
from frontier_data import FOLDER
from orientation37_sources import OUT as FORMER
from protocol import HERE,SEED,course,digest,read
from retry_candidates import rides
from side_passage_native_decisions import OUT as SOURCE
from side_passage_student import OUT as STUDENTS
from teacher_fork_probe import choose_many,drive
from train_policy_drift import network

OUT=HERE/"side-passage-student-outcomes"


def main():
    torch.set_num_threads(1)
    roots={k:STUDENTS/k/"models/warm/2048" for k in ("prior","pair","hard")}
    spec=dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
              source=digest(FORMER/"result.json"),decisions=digest(SOURCE/"result.json"),
              models={k:digest(f/"weights.pt") for k,f in roots.items()},
              design="After the dev38 prior-control preparation at 2048 updates compare all three equal-budget "
              "82-choice students on the complete native train960 and held40. No action substitutions on these "
              "free episodes. Split the 960 by 70 helpful target parents, 12 protective, other 689 with certified "
              "native completion tapes, and 189 outside that bank. Separately restore all 82 exact original "
              "training prefixes and let each pupil act freely: measure agreement with the actual winning action, "
              "real terminal completion, and whether that same public input occurred during its unconstrained "
              "native episode. Retain every physical tape and pair against the original 37 policy. Training "
              "strata are not validation and the seven-width cohort is not used for optimization in this run.")
    course.register(OUT/"registration.json",spec)
    bank=read(SOURCE/"result.json")["cases"]
    corrected={}
    for tid,sha in bank.items():
        file=SOURCE/"cases"/(tid+".json")
        assert digest(file)==sha
        c=read(file)
        if c.get("counterfactual") and c["original"]["success"]!=c["counterfactual"]["success"]:
            corrected[tid]=c
    assert len(corrected)==82
    parent_files=read(FORMER/"result.json")["for37"]
    result={}
    for arm,root in roots.items():
        net=network(root/"weights.pt")
        sums=defaultdict(Counter)
        fixes=defaultdict(Counter)
        hashes={}
        for split,rows in (("train",read(FOLDER/"train.json")["native"]),("held",read(FOLDER/"probe.json")["native"])):
            for i in range(0,len(rows),20):
                if (HERE/"verified-target.json").exists():
                    return
                sub=rows[i:i+20]
                name=f"{i:04d}.json"
                base=FORMER/split/name
                assert digest(base)==parent_files[split][name]
                f=OUT/arm/split/name
                if not f.exists():
                    course.register(f,rides(net,sub,0.,SEED))
                hashes[f.relative_to(OUT).as_posix()]=digest(f)
                for row,b,a in zip(sub,read(base),read(f),strict=True):
                    assert row["name"]==b["name"]==a["name"]
                    tid=row["task_id"]
                    labels=[split]
                    if split=="train":
                        labels.append("other-bank" if tid in bank else "outside-bank")
                        if tid in corrected:
                            c=corrected[tid]
                            label="protective" if b["success"] else "helpful"
                            labels[-1]=label
                            dst=OUT/arm/"restored"/(tid+".json")
                            if not dst.exists():
                                env=course.CourseRide(row)
                                t=c["step"]
                                for cmd in b["commands"][:t]:
                                    assert not env.step(int(cmd))[1]
                                view=env.view()
                                cache={}
                                choose_many(net,[view],cache)
                                chosen=cache[view]
                                win=int((c["original"] if b["success"] else c["counterfactual"])["commands"][t])
                                seen,free=drive(net,course.CourseRide(row),cache)
                                assert free==a
                                after=drive(net,env,cache)[1]
                                course.register(dst,dict(parent=tid,step=t,first=chosen,correct=win,source=c["original"]["commands"][t],
                                                saw=view in set(seen),same_prefix=free["commands"][:t]==b["commands"][:t],
                                                restored=after))
                            z=read(dst)
                            hashes[dst.relative_to(OUT).as_posix()]=digest(dst)
                            fixes[label].update(n=1,selected=z["first"]==z["correct"],saw=z["saw"],same_prefix=z["same_prefix"],
                                                won=z["restored"]["success"],both=z["first"]==z["correct"] and z["restored"]["success"])
                    for l in labels:
                        sums[l].update(n=1,before=b["success"],after=a["success"],gained=not b["success"] and a["success"],
                                       lost=b["success"] and not a["success"])
        assert sums["held"]["after"]==read(root/"summary.json")["probe"]["native"]["wins"]
        assert [sums[k]["n"] for k in ("helpful","protective","other-bank","outside-bank")]==[70,12,689,189]
        result[arm]=dict(counts=sums,restored=fixes,files=hashes,dev=read(root/"summary.json")["dev"])
        print("Physical width decisions and transfer",arm,{k:v["after"] for k,v in sums.items()},
              {k:dict(v) for k,v in fixes.items()},flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),models=result))


if __name__=="__main__":
    main()
