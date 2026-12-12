"""Экспозиция учебных пар, выбор в записанном состоянии и самостоятельные поездки."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from frontier_data import FOLDER
from policy_impl import batch, encode
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides
from size39_behavior import OUT as BEFORE
from train_policy_drift import network
import two39_training as series

OUT=HERE/"two39-behavior"
ARMS=("reference","first","both")


def place(arm):
    return series.control.OUT/series.BASE if arm=="reference" else series.OUT/arm


def draws():
    _,_,opts,_=series.load()
    family,offset,_=opts[0]
    parents=read(series.BANK/"data.json")["parents"]
    rng=[np.random.default_rng(SEED) for a in range(2)]
    occurrences=Counter()
    result={}
    for step in range(1,max(series.PREP)+1):
        a,b=[series.draw(rng[j],opts,arm)for j,arm in enumerate(series.ARMS)]
        assert rng[0].bit_generator.state==rng[1].bit_generator.state
        initial=Counter()
        second=Counter()
        for u,v in zip(a[72:88],b[72:88],strict=True):
            i,ori=divmod(int(v-offset),8)
            if i>=485:
                item=parents[i]
                group=(item["task"],ori)
                if item["which"]==0:
                    assert u==v
                    initial[group]+=1
                    occurrences[item["task"]]+=1
                else:
                    assert item["which"]==1 and u<offset+8*485
                    second[group]+=1
        assert initial==second
        if step in series.PREP:
            result[str(step)]=dict(counts=occurrences.copy(),distinct=len(occurrences),total=sum(occurrences.values()))
    for arm in ARMS:
        state=torch.load(place(arm)/"models/warm/state.pt",map_location="cpu",weights_only=False)
        assert state["step"]==max(series.PREP) and state["rng"]==rng[0].bit_generator.state
    course.register(OUT/"exposure.json",result)
    print("Exposure",[(x["distinct"],x["total"])for x in result.values()],flush=True)
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    previous=read(BEFORE/"result.json")
    assert previous["tasks"]==digest(BEFORE/"tasks.json")
    spec=dict(code=digest(Path(__file__)),protocol=digest(series.OUT/"registration.json"),
              inputs=previous["tasks"],source=digest(BEFORE/"result.json"),train=digest(FOLDER/"train.json"),
              trainer=digest(Path(series.__file__)),sampler=digest(Path(series.control.__file__)),
              design="Reconstruct all final RNG states and exposure to first inputs and matched second ones. "
              "Compare the three arms on 44 paired training parents at five budgets: independent free ride "
              "versus decisions on identical native observations. No changes to selection or dev.")
    course.register(OUT/"registration.json",spec)
    exposure=draws()
    rows={t["task_id"]:t for t in read(FOLDER/"train.json")["native"]}
    tasks={k:v for k,v in read(BEFORE/"tasks.json").items() if v["kind"]=="pair"}
    assert len(tasks)==44 and tasks.keys()==exposure["2048"]["counts"].keys()
    states=[]
    for tid,t in tasks.items():
        assert "train" in rows[tid]["name"]
        for key in ("prefix","prefix2"):
            env=course.CourseRide(rows[tid])
            for c in t[key]: assert not env.step(int(c))[1]
            states.append(encode(env.view()))
    results={}
    for step in series.PREP:
        seen=exposure[str(step)]["counts"]
        for arm in ARMS:
            if (HERE/"verified-target.json").exists():return
            root=place(arm)/"models/warm"/str(step)
            w=root/"weights.pt"
            assert digest(w)==read(root/"summary.json")["weights"]
            label=f"{arm}-{step}"
            folder=OUT/label
            actor=network(w)
            acts=torch.cat([actor(*batch(states[i:i+32],"cpu")).argmax(1) for i in range(0,len(states),32)]).tolist()
            files={}
            summary={}
            for i in range(0,len(tasks),16):
                ids=list(tasks)[i:i+16]
                path=folder/f"{i:02d}.json"
                if not path.exists():course.register(path,rides(actor,[rows[k] for k in ids],0.,SEED))
                files[path.name]=digest(path)
                for j,(tid,rec) in enumerate(zip(ids,read(path),strict=True),i):
                    assert rec["name"]==rows[tid]["name"]
                    q=tasks[tid]
                    pair=acts[2*j:2*j+2]
                    good=[pair[n]==q["winner"+k] for n,k in enumerate(("","2"))]
                    same=[]
                    for n,key in enumerate(("prefix","prefix2")):
                        prefix=q[key]
                        same.append(rec["commands"].startswith(prefix))
                        if same[-1]:
                            assert int(rec["commands"][len(prefix)])==pair[n]
                    used=same[1] and good[1]
                    if same[1]:assert same[0] and good[0]
                    for bucket in (q["panel"],"all","sampled" if tid in seen else "unsampled"):
                        c=summary.setdefault(bucket,Counter())
                        c.update(n=1,match=good[0],second=good[1],both=all(good),prefix=same[0],
                                 prefix2=same[1],through=used,win=rec["success"],via2=used and rec["success"],
                                 commands=rec["steps"])
            if arm=="reference" and step in (512,2048):
                for part in ("pilot","confirmation"):
                    old=previous["scores"][f"hard-rotated-{step}-485"][part+"-pair"]
                    assert all(summary[part][k]==old[k] for k in old if k in summary[part])
            assert summary["sampled"]["n"]==len(seen)
            course.register(folder/"summary.json",dict(weights=digest(w),files=files,scores=summary,actions=acts))
            results[label]=summary
            print(label,[summary["all"][k]for k in ("match","second","both","win","via2")],flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),
                exposure=digest(OUT/"exposure.json"),scores=results))


if __name__=="__main__":
    main()
