"""Собрать учебные цели двух слепых политик по исходам их реальных продолжений."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np
import torch

from achieved34_train import OUT as NEW
from frontier_data import FOLDER
from leader_frontier import OUT as OLD
from paired_policy_suffix import OUT as FORKS, PARENTS
from policy_impl import Navigator, SIDE, batch, encode
from protocol import HERE, course, digest, read

OUT=HERE/"paired-policy-student"


@torch.inference_mode()
def encode_map(tid,row,old,new,case,nets):
    anchors=[]
    decisions=defaultdict(list)
    for k,record in (("old",old),("new",new)):
        wanted={f["step"]:f for f in case[k] if bool(f["record"]["success"])!=bool(record["success"])}
        env=course.CourseRide(row)
        seen={}
        for i,a in enumerate(record["commands"]):
            v=env.view()
            if k=="new": seen.setdefault(v,i)
            if i in wanted:
                f=wanted[i]
                winner=k if record["success"] else ("old" if k=="new" else "new")
                cmd=f["source_action"] if record["success"] else f["alternative"]
                gain=record["actual_return"] if record["success"] else f["record"]["actual_return"]
                assert cmd in range(8) and .85-1e-8<=gain<=1.
                decisions[v].append((winner,cmd,gain,k,i))
            assert env.step(int(a))[1]==(i+1==record["steps"])
        assert env.record()==record
        if k=="new":
            anchors=random.Random("E103-policy-anchor/"+tid).sample(list(seen.items()),min(4,len(seen)))
    observations=[]
    annotations=[]
    rejected=0
    for v,i in anchors:
        observations.append(encode(v))
        annotations.append(dict(kind="anchor",winner="new",cmd=int(new["commands"][i]),reward=1.,source="new",step=i))
    for v,alternatives in decisions.items():
        labels={a[:2] for a in alternatives}
        if len(labels)>1:
            rejected+=1
            continue
        winner,cmd,reward,source,i=max(alternatives,key=lambda a:a[2])
        observations.append(encode(v))
        annotations.append(dict(kind="decision",winner=winner,cmd=cmd,reward=reward,source=source,step=i))
    arrays={k:[] for k in ("packed_grid","geometry","local","prior","chosen","hard","weight","critical","old_wins")}
    for start in range(0,len(observations),32):
        states=observations[start:start+32]
        inputs=batch(states,"cpu")
        probs={k:(net(*inputs)/.25).softmax(1).numpy() for k,net in nets.items()}
        for j,(grid,geo,vec) in enumerate(states):
            tag=annotations[start+j]
            goal=probs[tag["winner"]][j]
            prior=probs["new"][j]
            assert int(goal.argmax())==tag["cmd"]
            if tag["kind"]=="decision": assert int(probs["old"][j].argmax())!=int(prior.argmax())
            canvas=np.zeros((SIDE,SIDE),np.uint8)
            canvas[:grid.shape[0],:grid.shape[1]]=grid
            hard=np.eye(8,dtype=np.float32)[tag["cmd"]] if tag["kind"]=="decision" else prior
            values=(canvas[:,::2]|(canvas[:,1::2]<<4),geo,vec,prior,goal,hard,tag["reward"],tag["kind"]=="decision",tag["winner"]=="old")
            for k,value in zip(arrays,values,strict=True): arrays[k].append(value)
    types=(np.uint8,np.int16,np.float32,np.float32,np.float32,np.float32,np.float32,np.uint8,np.uint8)
    return {k:np.asarray(v,dtype=t) for (k,v),t in zip(arrays.items(),types,strict=True)},annotations,rejected


def main():
    torch.set_num_threads(1)
    fork=read(FORKS/"result.json")
    assert fork["eligible"]
    bank={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    spec=dict(code=digest(Path(__file__)),forks=digest(FORKS/"result.json"),train=digest(FOLDER/"train.json"),
              sources={k:digest(f/"weights.pt") for k,f in PARENTS.items()},
              design="On both archived original greedy training paths, at each certified disagreement where exactly one frozen teacher's full continuation succeeds, record the same pre-action public input, the successful policy's soft distribution and its greedy action. Collapse duplicates within each original map and reject contradictory winners at identical observations. Add up to four uniformly sampled unique public observations from the online34 ride per map with its unchanged soft targets for retention. Full policy suffix determines a label; successful one-step substitution is not assumed.")
    course.register(OUT/"data-registration.json",spec)
    nets={}
    for k,f in PARENTS.items():
        net=Navigator().eval()
        net.load_state_dict(torch.load(f/"weights.pt",map_location="cpu",weights_only=True)["state"])
        nets[k]=net
    counts=Counter()
    shards=[]
    for tid,row in sorted(bank.items()):
        if (HERE/"verified-target.json").exists(): return
        path=OUT/"shards"/(tid+".npz")
        receipt=path.with_suffix(".json")
        if not receipt.exists():
            f=FORKS/"cases"/(tid+".json")
            assert digest(f)==fork["cases"][tid] and "train" in row["name"]
            old=read(OLD/"calibration"/(tid+".json"))["greedy"]
            new=read(NEW/"cases"/(tid+".json"))["greedy"]
            arrays,tags,rejected=encode_map(tid,row,old,new,read(f),nets)
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as file: np.savez_compressed(file,**arrays)
            tmp.replace(path)
            course.register(receipt,dict(task=tid,sha=digest(path),tags=tags,rejected=rejected))
        r=read(receipt)
        assert r["task"]==tid and digest(path)==r["sha"]
        tags=r["tags"]
        counts.update(maps=1,states=len(tags),rejected=r["rejected"],decision=sum(t["kind"]=="decision" for t in tags),
                      old_target=sum(t["winner"]=="old" for t in tags),anchor=sum(t["kind"]=="anchor" for t in tags))
        shards.append(dict(task=tid,sha=r["sha"],states=len(tags),receipt=digest(receipt)))
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),counts=counts,shards=shards))
    print("Teacher targets from physical native suffixes",dict(counts),flush=True)


if __name__=="__main__":
    main()
