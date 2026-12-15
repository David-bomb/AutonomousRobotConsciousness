"""Поиск учебных задач, где жадная политика терпит неудачу, но её выборка уже даёт финиш."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import torch
from frontier_data import BANDS, FOLDER
from protocol import DONORS, HERE, course, digest, read
from policy_impl import Navigator, batch, encode

OUT=HERE/"greedy-retry"
SAMPLES=8


@torch.no_grad()
def rides(net,rows,temperature,seed):
    generator=torch.Generator().manual_seed(seed)
    envs=[course.CourseRide(row) for row in rows]
    active=list(range(len(envs)))
    cache={}
    while active:
        views=[envs[i].view() for i in active]
        fresh=list(dict.fromkeys(v for v in views if v not in cache))
        if fresh:
            logits=net(*batch([encode(v) for v in fresh],"cpu"))
            actions=(logits/temperature).softmax(1) if temperature else logits.argmax(1)
            cache.update(zip(fresh,actions.unbind()))
        values=torch.stack([cache[v] for v in views])
        selected=values.multinomial(1,generator=generator).flatten().tolist() if temperature else values.tolist()
        active=[i for i,a in zip(active,selected) if not envs[i].step(a)[1]]
    return [e.record() for e in envs]


def main():
    torch.set_num_threads(1)
    net=Navigator()
    net.load_state_dict(torch.load(DONORS["grpo"],map_location="cpu",weights_only=True)["state"])
    net.eval()
    pools=read(FOLDER/"train.json")
    sample=[]
    for band in BANDS:
        by_family=defaultdict(list)
        for row in pools[band]:
            by_family[row["family"]].append(row)
        for family,rows in sorted(by_family.items()):
            chosen=random.Random(f"E103-hard-start/{family}/{band}").sample(rows,12)
            sample.extend((band,r) for r in chosen)
    assert len(sample)==720 and len({r["task_id"] for _,r in sample})==720
    course.register(OUT/"registration.json",dict(train=digest(FOLDER/"train.json"),donor=digest(DONORS["grpo"]),
           script=digest(Path(__file__)),tasks=[(b,r["task_id"]) for b,r in sample],
           draws=SAMPLES,temperatures=[.25,.5],device="CPU frozen diagnostic",seed=103064))
    candidates={}
    by_band={band:Counter() for band in BANDS}
    for start in range(0,len(sample),16):
        group=sample[start:start+16]
        file=OUT/"calibration"/f"batch-{start//16:02d}.json"
        if not file.exists():
            greedy=rides(net,[r for _,r in group],0.,103064+start)
            data=[]
            for j,((band,row),greedy_ride) in enumerate(zip(group,greedy)):
                item=dict(id=row["task_id"],name=row["name"],band=band,family=row["family"],greedy=greedy_ride)
                if not greedy_ride["success"]:
                    for t in (.25,.5):
                        item[str(t)]=rides(net,[row]*SAMPLES,t,103064+start+j)
                data.append(item)
            course.register(file,data)
        for item, (band,row) in zip(read(file),group,strict=True):
            assert item["id"]==row["task_id"] and item["band"]==band
            total=by_band[band]
            total["tasks"]+=1
            g=item["greedy"]
            total["screening_commands"]+=g["steps"]
            total["screening_rides"]+=1
            if g["success"]:
                kind="greedy_success"
            else:
                sampled=[item[str(t)] for t in (.25,.5)]
                wins=[sum(r["status"]=="SUCCESS" for r in group) for group in sampled]
                kind="sample_025" if wins[0] else "only_050" if wins[1] else "no_sampled_finish"
                total["screening_commands"]+=sum(r["steps"] for group in sampled for r in group)
                total["screening_rides"]+=2*SAMPLES
            total[kind]+=1
            candidates[item["id"]]=kind
        print("train calibration",start+len(group),flush=True)
    course.register(OUT/"candidates.json",dict(totals=by_band,labels=candidates,registration=digest(OUT/"registration.json")))
    print({k:dict(v) for k,v in by_band.items()},flush=True)

if __name__=="__main__":
    main()
