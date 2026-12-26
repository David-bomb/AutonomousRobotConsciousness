"""Проверить, сохраняется ли выученная команда на физических поворотах одной учебной ситуации."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from frontier_data import FOLDER
from paired_policy_data import NEW, OLD, FORKS, OUT as BANK
from policy_impl import Navigator, batch, encode
from protocol import HERE, course, digest, read
from rotation_probe import action_map, transformed

OUT=HERE/"paired-orientation-audit"


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    models={k:BANK/k/"models/warm/2048/weights.pt" for k in ("prior","chosen","hard")}
    spec=dict(driver=digest(Path(__file__)),train=digest(FOLDER/"train.json"),pack=digest(BANK/"data.json"),
              attribution=digest(HERE/"paired-gain-attribution/result.json"),weights={k:digest(f) for k,f in models.items()},
              design="For all 221 native training decision labels used in the three equal-budget preparations, recover "
              "the actual successful full action tape and play all eight dihedral transforms in native physics. From the "
              "same encoded pre-action observation score the matching transformed movement with all three frozen nets. "
              "Compare original versus seven transformed accuracies averaged per parent, separately for both winning "
              "teachers. Register matched orientation augmentation only if the hard-target preparation improves on prior "
              "by >=10 percentage points on original older-teacher decisions and loses >=10 points of that improvement "
              "on the transformed orientations, with positive attenuation in at least four families. These are transformations "
              "of known train geometries, not held validation. No new optimizer or use of dev for labels.")
    course.register(OUT/"registration.json",spec)
    nets={}
    for k,path in models.items():
        net=Navigator().eval()
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"])
        nets[k]=net
    files={}
    groups=defaultdict(lambda:defaultdict(list))
    for entry in read(BANK/"data.json")["shards"]:
        if (HERE/"verified-target.json").exists(): return
        tid=entry["task"]
        receipt=BANK/"shards"/(tid+".json")
        assert digest(receipt)==entry["receipt"]
        tags=[t for t in read(receipt)["tags"] if t["kind"]=="decision"]
        if not tags: continue
        row=tasks[tid]
        path=OUT/"cases"/(tid+".json")
        if not path.exists():
            cases=read(FORKS/"cases"/(tid+".json"))
            base={"old":read(OLD/"calibration"/(tid+".json"))["greedy"],"new":read(NEW/"cases"/(tid+".json"))["greedy"]}
            results=[]
            for tag in tags:
                src=tag["source"]
                step=tag["step"]
                ride=base[src] if src==tag["winner"] else next(f["record"] for f in cases[src] if f["step"]==step)
                assert ride["success"] and ride["actual_return"]==tag["reward"] and int(ride["commands"][step])==tag["cmd"]
                states=[]
                labels=[]
                for ori in range(8):
                    mirror,turns=divmod(ori,4)
                    env=course.CourseRide(transformed(row,turns,bool(mirror)))
                    moves=action_map(turns,bool(mirror))
                    for j,cmd in enumerate(ride["commands"]):
                        if j==step:
                            states.append(encode(env.view()))
                            labels.append(moves[int(cmd)])
                        assert env.step(moves[int(cmd)])[1]==(j+1==ride["steps"])
                    actual=env.record()
                    assert all(actual[field]==ride[field] for field in ("success","actual_return","steps","shortest","bumps","refuels","repairs"))
                inputs=batch(states,"cpu")
                policies={}
                for k,net in nets.items():
                    prob=(net(*inputs)/.25).softmax(1)
                    policies[k]=dict(action=prob.argmax(1).tolist(),probability=prob[range(8),labels].tolist())
                results.append(dict(source=src,winner=tag["winner"],step=step,labels=labels,policies=policies,
                                    steps=ride["steps"],commands=ride["commands"]))
            course.register(path,dict(task=tid,results=results))
        files[tid]=digest(path)
        ds=read(path)["results"]
        assert len(ds)==len(tags)
        for d in ds:
            scores=[]
            for k in models:
                matched=np.asarray(d["policies"][k]["action"])==d["labels"]
                scores.extend((float(matched[0]),float(matched[1:].mean())))
            for group in (d["winner"],d["winner"]+"/"+row["family"]):
                groups[group][tid].append(scores)
    stats={}
    for group,parents in groups.items():
        p=np.mean([np.mean(examples,axis=0) for examples in parents.values()],axis=0)
        stats[group]=dict(parents=len(parents),decisions=sum(map(len,parents.values())),
                          original_gain=float(p[4]-p[0]),rotated_gain=float(p[5]-p[1]),attenuation=float((p[4]-p[0])-(p[5]-p[1])),
                          accuracy={k:dict(original=float(p[2*i]),transformed=float(p[2*i+1])) for i,k in enumerate(models)})
    old=stats["old"]
    fs=sum(v["attenuation"]>0 for k,v in stats.items() if k.startswith("old/"))
    assert old["decisions"]+stats["new"]["decisions"]==221
    gate=old["original_gain"]>=.1 and old["attenuation"]>=.1 and fs>=4
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),cases=files,stats=stats,
                    positive_attenuation_families=fs,eligible=gate))
    print("Physical orientation transfer at actual winning decisions",old,fs,gate,flush=True)


if __name__=="__main__": main()
