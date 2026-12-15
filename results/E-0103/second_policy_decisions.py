"""Собрать реальные учебные развилки между подготовительным агентом 37 и широким донором."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from frontier_data import FOLDER
from orientation37_sources import OUT as PROFILE,BANK
from orientation37_transfer import PARENT
from paired_policy_data import encode_map
from paired_policy_suffix import branches
from policy_impl import Navigator,SIDE,batch,encode
from protocol import HERE,course,digest,read
from rotation_probe import transformed,action_map

OUT=HERE/"second-policy-decisions"


def save(path,arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path,allow_pickle=False) as archive:
            assert set(archive.files)==set(arrays) and all(np.array_equal(archive[k],v) for k,v in arrays.items())
        return
    temp=path.with_suffix(".tmp")
    with temp.open("wb") as file: np.savez_compressed(file,**arrays)
    temp.replace(path)


@torch.inference_mode()
def orientations(row,tag,ride,net):
    step=tag["step"]
    assert ride["success"] and int(ride["commands"][step])==tag["cmd"] and ride["actual_return"]==tag["reward"]
    states=[]
    labels=[]
    for ori in range(8):
        mirror,turns=divmod(ori,4)
        moves=action_map(turns,bool(mirror))
        env=course.CourseRide(transformed(row,turns,bool(mirror)))
        for i,c in enumerate(ride["commands"]):
            if i==step:
                states.append(encode(env.view()))
                labels.append(moves[int(c)])
            assert env.step(moves[int(c)])[1]==(i+1==ride["steps"])
        actual=env.record()
        assert all(actual[k]==ride[k] for k in ("success","actual_return","steps","shortest","bumps","refuels","repairs"))
    prior=(net(*batch(states,"cpu"))/.25).softmax(1).numpy()
    result=[]
    for j,(grid,geo,vec) in enumerate(states):
        canvas=np.zeros((SIDE,SIDE),np.uint8)
        canvas[:grid.shape[0],:grid.shape[1]]=grid
        result.append((canvas[:,::2]|(canvas[:,1::2]<<4),geo,vec,labels[j],prior[j],tag["reward"]))
    return result


def main():
    torch.set_num_threads(1)
    profile=read(PROFILE/"result.json")
    choice=profile["nominee"]
    assert choice is not None
    source=read(BANK/"registration.json")["actors"][choice]
    weights={"new":PARENT/"weights.pt","old":HERE/source["path"]/"weights.pt"}
    spec=dict(code=digest(Path(__file__)),profile=digest(PROFILE/"result.json"),train=digest(FOLDER/"train.json"),
              weights={k:digest(f) for k,f in weights.items()},alternate=choice,
              design="On all 960 original train maps reproduce the fixed native rides of the newly prepared dev37 network "
              "and its train-nominated complementary policy. From each actual greedy path compare the first, median and "
              "last distinct public disagreements with the actual other policy controlling all subsequent commands to native "
              "termination. Keep decision labels only when one continuation finishes and the other fails, deduplicate public "
              "states, reject conflicting winners. The older label here means the alternate actor. Preserve up to four ordinary "
              "public occupancy anchors per parent. For all winning decision targets physically transform the ACTUAL successful "
              "full tape in eight orientations, check native terminal outcome and re-evaluate the single dev37 anchor probabilities "
              "on each transformed state. No hidden stock as an input, planner label or switching at deployment. Proceed to matched "
              "single-network study only for >=60 unique alternate-winning decision states across >=30 parents and >=4 families.")
    course.register(OUT/"data-registration.json",spec)
    nets={}
    for k,f in weights.items():
        net=Navigator().eval()
        net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True)["state"])
        nets[k]=net
    tasks=read(FOLDER/"train.json")["native"]
    shards=[]
    counts=Counter()
    families=set()
    solved={}
    for batch_start in range(0,len(tasks),20):
        name=f"{batch_start:04d}.json"
        paths={"new":PROFILE/"train"/name,"old":BANK/choice/"train"/name}
        assert digest(paths["new"])==profile["for37"]["train"][name] and digest(paths["old"])==profile["other_refs"]["train"][choice][name]
        bases={k:read(f) for k,f in paths.items()}
        for ix,row in enumerate(tasks[batch_start:batch_start+20]):
            if (HERE/"verified-target.json").exists(): return
            tid=row["task_id"]
            recs={k:v[ix] for k,v in bases.items()}
            assert all(v["name"]==row["name"] for v in recs.values())
            fork_file=OUT/"cases"/(tid+".json")
            if not fork_file.exists():
                course.register(fork_file,dict(task=tid,old=branches(nets["new"],row,recs["old"]),new=branches(nets["old"],row,recs["new"])))
            case=read(fork_file)
            path=OUT/"shards"/(tid+".npz")
            receipt=path.with_suffix(".json")
            rotated=OUT/"oriented"/(tid+".npz")
            if not receipt.exists():
                arr,tags,rejected=encode_map(tid,row,recs["old"],recs["new"],case,nets)
                save(path,arr)
                variants=[]
                for tag in tags:
                    if tag["kind"]!="decision": continue
                    src=tag["source"]
                    ride=recs[src] if src==tag["winner"] else next(f["record"] for f in case[src] if f["step"]==tag["step"])
                    variants.extend(orientations(row,tag,ride,nets["new"]))
                if variants:
                    cols=("packed_grid","geometry","local","action","prior","weight")
                    types=(np.uint8,np.int16,np.float32,np.int32,np.float32,np.float32)
                    save(rotated,{k:np.asarray(v,dtype=d) for k,v,d in zip(cols,zip(*variants,strict=True),types,strict=True)})
                course.register(receipt,dict(task=tid,sha=digest(path),tags=tags,rejected=rejected,variants=len(variants),
                                oriented=digest(rotated) if variants else None,forks=digest(fork_file)))
            meta=read(receipt)
            assert meta["sha"]==digest(path) and meta["forks"]==digest(fork_file)
            if meta["variants"]: assert meta["oriented"]==digest(rotated)
            tags=meta["tags"]
            alternate=sum(t["kind"]=="decision" and t["winner"]=="old" for t in tags)
            decisions=sum(t["kind"]=="decision" for t in tags)
            assert meta["variants"]==8*decisions
            if alternate: families.add(row["family"])
            fs=[f["record"] for k in recs for f in case[k]]
            if not any(r["success"] for r in recs.values()):
                wins=[r for r in fs if r["success"]]
                if wins: solved[tid]=min(wins,key=lambda r:(r["steps"],r["commands"]))
            counts.update(maps=1,states=len(tags),decisions=decisions,alternate=alternate,alternate_parents=alternate>0,
                          anchors=len(tags)-decisions,oriented=meta["variants"],rejected=meta["rejected"],forks=len(fs),
                          fork_commands=sum(r["steps"] for r in fs))
            shards.append(dict(task=tid,sha=meta["sha"],states=len(tags),receipt=digest(receipt)))
    gate=counts["alternate"]>=60 and counts["alternate_parents"]>=30 and len(families)>=4
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),counts=counts,shards=shards,
                    families=sorted(families),new_to_both_greedy=solved,training_eligible=gate))
    print("New complementary decision collection",dict(counts),sorted(families),"rescues absent from both complete greedy paths",len(solved),"eligible",gate,flush=True)


if __name__=="__main__": main()
