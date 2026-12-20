"""Пересчитать оценки на успешных учебных маршрутах фазы 194 до и после блока."""
from collections import Counter, defaultdict
from pathlib import Path
import json
from statistics import median
import torch

from protocol import HERE,course,digest,read
from service_requiredtransfer194 import RUN,OUT,PARENTS,FOLDER
from service_radial47 import policy
from policy_impl import batch,encode


def encode_ride(row,p):
    sim=course.CourseRide(row)
    inputs=[]
    votes=defaultdict(Counter)
    for i,action in enumerate(p["commands"]):
        view=encode(sim.view())
        inputs.append(view)
        cells,geom,local=view
        key=(cells.tobytes(),tuple(geom),local.tobytes())
        votes[key][int(action)]+=1
        assert sim.step(int(action))[1]==(i+1==len(p["commands"]))
    assert p==sim.record() and p["success"]
    conflicts=sum(sum(c.values())-max(c.values())for c in votes.values())
    return inputs,conflicts


def metrics(values,indices):
    ix=torch.arange(len(indices))
    q=values.double()
    best=q.argmax(1)
    margin=q.clone()
    margin[ix,indices]=-torch.inf
    gap=margin.max(1).values-q[ix,indices]
    assert torch.isfinite(gap).all()
    logp=(q/.25).log_softmax(1)[ix,indices]
    return best,gap,logp


def compare(inputs,old,new,ride,first):
    indices=torch.tensor(list(map(int,ride["commands"])),dtype=torch.long)
    views=[batch(inputs[i:i+32],"cpu")for i in range(0,len(indices),32)]
    results=[]
    for net in (old,new):
        q=torch.cat([net(*v)for v in views])
        results.append(metrics(q,indices))
    (p0,g0,l0),(p1,g1,l1)=results
    pos=torch.where(p0!=indices)[0]
    assert len(pos)
    i=int(pos[0])
    if first is not None:
        assert i==next(j for j,(a,b)in enumerate(zip(ride["commands"],first["commands"]))if a!=b)
        assert int(p0[i])==int(first["commands"][i])
    return dict(steps=len(indices),initial_disagreements=len(pos),final_disagreements=int((p1!=indices).sum()),
        first_index=i,before=int(p0[i]),desired=int(indices[i]),after=int(p1[i]),
        gap_before=float(g0[i]),gap_after=float(g1[i]),logp_before=float(l0.mean()),logp_after=float(l1.mean()),
        fixed=int((p1[pos]==indices[pos]).sum()),improved=int((g1[pos]<g0[pos]).sum()),
        spoiled=int(((p1!=indices)&(p0==indices)).sum()))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    series=read(RUN/"complete.json")
    reg=read(RUN/"registration.json")
    transfer=read(OUT/"result.json")
    assert transfer["complete"]==digest(RUN/"complete.json") and reg["train"]==digest(FOLDER/"train.json")
    assert reg["temperature"]==.25
    rows={p["task_id"]:p for p in read(FOLDER/"train.json")["native"]}
    assert len(rows)==960 and all("train"in p["name"]for p in rows.values())
    initial={}
    observed={}
    for k,path in PARENTS.items():
        assert reg["weights"][k]==digest(path/"weights.pt")
        initial[k]=policy(path/"weights.pt","cpu")
        observed[k]=read(OUT/f"{k}.json")
    samples=[]
    files={}
    for point in series["outcomes"]+series["repeat"]:
        if point["planned_groups"]!=42:continue
        parent=point["initial"]
        name=f'grpo-g4-{point["origin"]}-s{point["seed"]}-requiredlesson49'
        folder=HERE/"runs"/name
        w=folder/str(point["commands"])/"weights.pt"
        assert digest(w)==point["weights"]
        net=policy(w,"cpu")
        log=folder/"groups.jsonl"
        events=[json.loads(line)for line in log.read_bytes().splitlines()]
        files[name]=digest(log)
        assert len(events)==42
        for g in events:
            if g["kind"]!="miss":continue
            for index,p in enumerate(g["rides"]):
                if not p["success"]:continue
                key=g["task"]
                inputs,conflict=encode_ride(rows[key],p)
                info=compare(inputs,initial[parent],net,p,observed[parent].get(key))
                samples.append(dict(branch=name,lesson=point["lesson"],parent=parent,seed=point["seed"],
                        group=g["group"],rollout=index,task=key,commands=p["commands"],
                        conflict_min=conflict,**info))
    assert len(files)==20 and len(samples)==96
    report=dict(driver=digest(Path(__file__)),train=reg["train"],verified=digest(OUT/"result.json"),files=files,
        phase=digest(RUN/"complete.json"),samples=samples,
        scope="Successful sampled trajectories on initially missed training tasks. Compare frozen initial "
              "and final weights at the same recorded inputs. Shared prefixes count once per branch. "
              "Conflicts use the full encoded triple of memory, geometry and public features.")
    course.register(OUT/"gaps.json",report)
    for tag in ("one","two","grow","ordinary","all"):
        data=[v for v in samples if tag=="all" or v["lesson"]==tag]
        print(tag,len(data),"conflicts",sum(v["conflict_min"]>0 for v in data),"median disagreements",
          median(v["initial_disagreements"]for v in data),"median first",median(v["gap_before"]for v in data),
          "closer",sum(v["gap_after"]<v["gap_before"]for v in data),"fixed first",sum(v["desired"]==v["after"]for v in data),
          "total errors/fixed/spoiled",[sum(v[k]for v in data)for k in ("initial_disagreements","fixed","spoiled")])


if __name__=="__main__":main()
