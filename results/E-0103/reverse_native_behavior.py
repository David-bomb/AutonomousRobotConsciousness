"""Воспроизвести частоту появления 46 добавленных исходных маршрутов и самостоятельную езду."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from protocol import HERE, SEED, course, digest, read
import reverse_native_training as exp
from frontier_data import FOLDER
from retry_candidates import rides
from train_policy_drift import network

OUT=HERE/"reverse-native-behavior"
ARM=("control",*exp.ARMS)


def source(k):
    return exp.base.OUT/"uniform725" if k=="control" else exp.OUT/k


def exposure():
    _,fs,layout,_,_=exp.load()
    counters=[Counter()for _ in ARM]
    rng=[np.random.default_rng(SEED)for k in ARM]
    stats={}
    for step in range(1,max(exp.trainer.STEPS)+1):
        a,b,c=[exp.sample(g,fs,layout,k)for g,k in zip(rng,ARM,strict=True)]
        assert np.array_equal(a[0][b[2]==0],b[0][b[2]==0]) and np.array_equal(b[0][c[2]!=2],c[0][c[2]!=2])
        for counter,(_,parent,kind) in zip(counters,(a,b,c),strict=True):
            counter.update((int(k),int(i))for i,k in zip(parent,kind))
        if step in exp.trainer.STEPS:
            stats[str(step)]={arm:[[sum(n for (k,_),n in counts.items() if k==v),sum(k==v for k,_ in counts)]for v in (0,1,2)]
                                  for arm,counts in zip(ARM,counters,strict=True)}
    for arm,g in zip(ARM,rng,strict=True):
        state=torch.load(source(arm)/"models/warm/state.pt",map_location="cpu",weights_only=False)
        assert state["step"]==max(exp.trainer.STEPS) and state["rng"]==g.bit_generator.state
    course.register(OUT/"exposure.json",stats)
    print("Exposure",stats["8192"],flush=True)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    reg=read(exp.OUT/"training-registration.json")
    assert reg["code"]==digest(Path(exp.__file__)) and reg["new"]==digest(exp.OUT/"data.json")
    spec=dict(code=digest(Path(__file__)),study=digest(exp.OUT/"training-registration.json"),
              train=digest(FOLDER/"train.json"),collector=digest(HERE/"retry_candidates.py"),
              design="One free greedy trajectory from A per acquired training map. Score direct five and inverse-only "
              "41 separately at all four cutoffs and start. Replay the three input streams and RNG states.")
    course.register(OUT/"registration.json",spec)
    exposure()
    pool=read(exp.OUT/"data.json")
    tasks={row["task_id"]:row for row in read(FOLDER/"train.json")["native"]}
    assert len(set(pool["direct"]))==5 and len(set(pool["inverse"]))==41
    assert set(pool["direct"]).isdisjoint(pool["inverse"])
    scores={}
    actors={"source":exp.base.PARENT}
    for b in exp.trainer.STEPS:
        for k in ARM:actors[f"{k}-{b}"]=source(k)/"models/warm"/str(b)
    for k,path in actors.items():
        if (HERE/"verified-target.json").exists():return
        weight=path/"weights.pt"
        assert digest(weight)==read(path/"summary.json")["weights"]
        actor=network(weight)
        z={}
        for tag in ("direct","inverse"):
            train=[tasks[t]for t in pool[tag]]
            assert all("train" in t["name"] for t in train)
            f=OUT/k/(tag+".json")
            if not f.exists():
                tape=[]
                for i in range(0,len(train),16):
                    tape.extend(rides(actor,train[i:i+16],0.,SEED))
                course.register(f,tape)
            data=read(f)
            assert [v["name"] for v in data]==[v["name"] for v in train]
            z[tag]=dict(wins=sum(v["success"]for v in data),maps=len(data),bumps=sum(v["bumps"]for v in data),
                        commands=sum(v["steps"] for v in data),mean_return=sum(v["actual_return"] for v in data)/len(data),
                        tape=digest(f))
        scores[k]=dict(weights=digest(weight),**z)
        print(k,z["direct"]["wins"],z["inverse"]["wins"],flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),
             exposure=digest(OUT/"exposure.json"),scores=scores))


if __name__=="__main__":
    main()
