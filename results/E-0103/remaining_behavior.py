"""Посчитать фактические предъявления добавленных маршрутов и самостоятельные учебные финиши."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from frontier_data import FOLDER
from protocol import HERE, SEED, course, digest, read
import remaining_native_training as exp
from retry_candidates import rides
from train_policy_drift import network

OUT=HERE/"remaining-behavior"


def match(tasks):
    old=read(exp.BANK/"result.json")["best"]
    new=read(exp.ACQUIRED/"result.json")["new"]
    taken=set()
    pairs=[]
    for tid,v in sorted(new.items()):
        n=v["record"]["steps"]
        ref=min((k for k in old if k not in taken and tasks[k]["family"]==tasks[tid]["family"]),
                key=lambda k:(abs(old[k]["record"]["steps"]-n),k))
        taken.add(ref)
        pairs.append(dict(new=tid,old=ref,family=tasks[tid]["family"],new_steps=n,old_steps=old[ref]["record"]["steps"]))
    assert len(pairs)==len(taken)==22
    return pairs


def check_exposure():
    _,families,bounds=exp.load()
    result={}
    for arm in exp.ARMS:
        rng=np.random.default_rng(SEED)
        new_use=Counter()
        total=Counter()
        for step in range(1,max(exp.trainer.STEPS)+1):
            _,parents,recent=exp.sample(rng,families,bounds,arm)
            new_use.update(parents[recent].tolist())
            total.update(parents.tolist())
            if step in exp.trainer.STEPS:
                result[f"{arm}-{step}"]=dict(total=sum(total.values()),seen=len(total),new=sum(new_use.values()),
                         new_seen=len(new_use),smallest=min(new_use.values(),default=0),largest=max(new_use.values(),default=0))
        state=torch.load(exp.OUT/arm/"models/warm/state.pt",map_location="cpu",weights_only=False)
        assert state["step"]==max(exp.trainer.STEPS) and state["rng"]==rng.bit_generator.state
        print(arm,result[f"{arm}-{step}"],flush=True)
    course.register(OUT/"exposure.json",result)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    cfg=read(exp.OUT/"registration.json")
    assert cfg["code"]==digest(Path(exp.__file__)) and cfg["train"]==digest(FOLDER/"train.json")
    assert cfg["bank"]==digest(exp.BANK/"result.json") and cfg["additional"]==digest(exp.ACQUIRED/"result.json")
    tasks={row["task_id"]:row for row in read(FOLDER/"train.json")["native"]}
    pairs=match(tasks)
    spec=dict(code=digest(Path(__file__)),study=digest(exp.OUT/"registration.json"),pairs=pairs,
              rides=digest(HERE/"retry_candidates.py"),design="One free greedy ride per original train map "
              "in the added 22 and 22 distinct old parents of the same family matched greedily by reference "
              "winning tape length, ties by task ID. Three warm branches, four cuts; replay RNG through 8192.")
    course.register(OUT/"registration.json",spec)
    check_exposure()
    refs={"source":exp.PARENT}
    for b in exp.trainer.STEPS:
        for arm in exp.ARMS:
            refs[f"{arm}-{b}"]=exp.OUT/arm/"models/warm"/str(b)
    scores={}
    for key,p in refs.items():
        if (HERE/"verified-target.json").exists():return
        weight=p/"weights.pt"
        assert digest(weight)==read(p/"summary.json")["weights"]
        actor=network(weight)
        report={}
        for group in ("new","old"):
            rows=[tasks[q[group]] for q in pairs]
            assert all("train" in x["name"]for x in rows)
            path=OUT/key/(group+".json")
            if not path.exists(): course.register(path,rides(actor,rows,0.,SEED))
            data=read(path)
            assert [v["name"]for v in data]==[v["name"]for v in rows]
            report[group]=dict(tape=digest(path),maps=len(rows),wins=sum(v["success"]for v in data),
                   commands=sum(v["steps"] for v in data),bumps=sum(v["bumps"] for v in data),
                   mean_return=sum(v["actual_return"] for v in data)/len(data))
        scores[key]=dict(weights=digest(weight),**report)
        print(key,report["new"]["wins"],report["old"]["wins"],flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),
                    exposure=digest(OUT/"exposure.json"),scores=scores))


if __name__=="__main__":
    main()
