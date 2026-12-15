"""Сопоставить знание конкретного действия и самостоятельный проезд после расширения."""
from collections import Counter
from pathlib import Path
import sys
import torch

from early39_size import OUT as WIDE, ARMS
from early39_expand import OUT as BANK
from early39_transfer_check import OUT as PANEL
from early39_forks import OUT as FORKS
from frontier_data import FOLDER
from leader39_choice_pack import OUT as OLD
from policy_impl import batch, encode
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides
from train_policy_drift import network
from two39_pack import OUT as PAIRS
from two39_choices import OUT as TRIALS

OUT=HERE/"size39-behavior"
STEPS=(512,2048)


def prepare():
    train={row["task_id"]:row for row in read(FOLDER/"train.json")["native"]}
    choices=read(BANK/"data.json")["parents"][301:]
    second=read(PAIRS/"data.json")["parents"][485:]
    first=read(PANEL/"selection.json")["entries"]
    ids=set(read(FORKS/"registration.json")["panels"]["confirmation"])
    tasks={}
    states=[]
    for q in choices:
        tid=q["task"]
        d=first[tid]
        assert q["step"]==d["step"] and q["winner"]==d["winner"]
        tasks[tid]=dict(family=train[tid]["family"],panel="confirmation" if tid in ids else "pilot",
                        kind="helpful" if q["helpful"] else "protective",prefix=d["prefix"],winner=q["winner"])
    for a,b in zip(second[::2],second[1::2],strict=True):
        tid=a["task"]
        assert tid not in tasks and b["task"]==tid and a["step"]<b["step"]
        src=TRIALS/"cases"/(tid+".json")
        assert digest(src)==a["trial"]==b["trial"]
        rec,=[item["record"] for item in read(src)["trials"] if item["arm"]=="twice"
              and item["start"]==a["step"] and item["changed"]==b["step"]]
        assert rec["success"]
        tasks[tid]=dict(family=train[tid]["family"],panel=a["panel"],kind="pair",
                        prefix=rec["commands"][:a["step"]],winner=a["winner"],
                        prefix2=rec["commands"][:b["step"]],winner2=b["winner"])
    for tid,meta in tasks.items():
        assert "train" in train[tid]["name"]
        for key in ("","2"):
            if "prefix"+key not in meta: continue
            env=course.CourseRide(train[tid])
            for c in meta["prefix"+key]:
                assert not env.step(int(c))[1]
            meta["index"+key]=len(states)
            states.append(encode(env.view()))
    assert len(tasks)==228 and len(states)==272
    return train,tasks,states


@torch.inference_mode()
def main(short):
    torch.set_num_threads(1)
    spec=dict(code=digest(Path(__file__)),bank=digest(BANK/"data.json"),pairs=digest(PAIRS/"data.json"),
              train=digest(FOLDER/"train.json"),reference=digest(OLD/"registration.json"),
              expanded=digest(WIDE/"registration.json"),collector=digest(HERE/"retry_candidates.py"),
              steps=STEPS,arms=ARMS,design="Compare skills at identical recorded public inputs versus "
              "free greedy rollouts from original A, 184 newly included parents plus 44 unseen decision pairs. "
              "Original train geometries only. Split pilot/confirmation. No selection or weight updates.")
    course.register(OUT/"registration.json",spec)
    train,tasks,states=prepare()
    course.register(OUT/"tasks.json",tasks)
    scores={}
    for step in (STEPS[:1] if short else STEPS):
        for arm in ARMS:
            for n,folder in ((301,OLD),(485,WIDE)):
                if (HERE/"verified-target.json").exists():return
                root=folder/arm/"models/warm"/str(step)
                source=root/"weights.pt"
                assert digest(source)==read(root/"summary.json")["weights"]
                name=f"{arm}-{step}-{n}"
                dest=OUT/name
                if not (dest/"summary.json").exists():
                    net=network(source)
                    acts=torch.cat([net(*batch(states[i:i+32],"cpu")).argmax(1)
                                    for i in range(0,len(states),32)]).tolist()
                    local={}
                    files={}
                    for i in range(0,len(tasks),16):
                        group=list(tasks)[i:i+16]
                        path=dest/f"{i:04d}.json"
                        if not path.exists():
                            course.register(path,rides(net,[train[t]for t in group],0.,SEED))
                        files[path.name]=digest(path)
                        for tid,rec in zip(group,read(path),strict=True):
                            q=tasks[tid]
                            assert rec["name"]==train[tid]["name"]
                            yes=acts[q["index"]]==q["winner"]
                            same=rec["commands"].startswith(q["prefix"])
                            if same:
                                assert int(rec["commands"][len(q["prefix"])])==acts[q["index"]]
                            z=local.setdefault(q["panel"]+"-"+q["kind"],Counter())
                            z.update(n=1,match=yes,prefix=same,reached_correct=same and yes,win=rec["success"],
                                     via=same and yes and rec["success"],commands=rec["steps"])
                            if q["kind"]=="pair":
                                ok=acts[q["index2"]]==q["winner2"]
                                reached=rec["commands"].startswith(q["prefix2"])
                                if reached:assert int(rec["commands"][len(q["prefix2"])])==acts[q["index2"]]
                                z.update(second=ok,both=yes and ok,prefix2=reached,via2=reached and ok and rec["success"])
                    course.register(dest/"summary.json",dict(weights=digest(source),actions=acts,files=files,scores=local))
                record=read(dest/"summary.json")
                assert digest(source)==record["weights"]
                for k,v in record["files"].items():assert digest(dest/k)==v
                scores[name]=record["scores"]
                print(name,[tuple(scores[name]["confirmation-"+k][a] for a in ("match","win","via"))
                      for k in ("helpful","protective","pair")],flush=True)
    course.register(OUT/("early.json" if short else "result.json"),dict(registration=digest(OUT/"registration.json"),
                    tasks=digest(OUT/"tasks.json"),scores=scores))


if __name__=="__main__":
    main(sys.argv[1:]==["--first"])
