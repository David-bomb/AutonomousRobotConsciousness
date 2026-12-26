"""Отделить изменение одного решения при прежнем продолжении от самостоятельной полной поездки."""
from pathlib import Path

import numpy as np
import torch

from frontier_data import FOLDER
from native_suffix_probe import PARENT
from policy_impl import Navigator
from protocol import HERE, course, digest, read
from rollout_values import OUT
from teacher_fork_probe import drive


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    specs=read(OUT/"nominations.json")["nominees"]
    nets={"donor":PARENT/"weights.pt"}
    for k,p in specs.items():
        path=OUT/"models"/p["arm"]/str(p["updates"])/"weights.pt"
        assert digest(path)==p["weights"]
        nets[k]=path
    with np.load(OUT/"train.npz",allow_pickle=False) as packed:
        data={k:packed[k] for k in packed.files}
    ids=read(OUT/"data-registration.json")["ids"]
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    split=read(HERE/"module-merge/registration.json")["split"]
    sample=set(split["fit"]+split["selection"])
    starts=np.array([i for i,(par,idx) in enumerate(zip(data["parent"],data["index"],strict=True)) if idx==0 and ids[par] in sample])
    assert len(starts)==len(sample)==240 and len(set(data["parent"][starts]))==240
    rewards=data["returns"]
    old=data["old"].argmax(1)
    base=rewards[np.arange(len(old)),old]>0
    results={}
    for name,file in nets.items():
        net=Navigator().eval()
        net.load_state_dict(torch.load(file,map_location="cpu",weights_only=True)["state"])
        actions=[]
        for i in range(0,len(old),32):
            part=slice(i,i+32)
            q=net(torch.from_numpy(data["grids"][part]),torch.from_numpy(data["geometry"][part]).long(),torch.from_numpy(data["local"][part]))
            actions.extend(q.argmax(1).tolist())
        act=np.asarray(actions)
        if name=="donor":
            assert np.array_equal(old,act)
        wins=rewards[np.arange(len(old)),act]>0
        folder=OUT/"fit-audit"/name
        tape=folder/"rides.json"
        if not tape.exists():
            rs=[]
            for tid in sorted(sample):
                _,record=drive(net,course.CourseRide(tasks[tid]),{})
                rs.append(record)
            course.register(tape,rs)
        rs=read(tape)
        assert len(rs)==240 and {r["name"] for r in rs}=={tasks[t]["name"] for t in sample}
        full={r["name"]:bool(r["success"]) for r in rs}
        full_wins=np.array([full[tasks[ids[data["parent"][i]]]["name"]] for i in starts])
        single=wins[starts]
        if name=="donor":
            assert np.array_equal(single,full_wins)
        results[name]=dict(weights=digest(file),tape=digest(tape),points=len(old),changed=int((act!=old).sum()),
            one_action_wins=int(wins.sum()),rescued=int((~base&wins).sum()),lost=int((base&~wins).sum()),
            possible_rescues=int((~base&(rewards.max(1)>0)).sum()),original_wins=int(base.sum()),native_maps=len(starts),
            wins_first_action_only=int(single.sum()),wins_full_policy=int(full_wins.sum()),
            only_first_action=int((single&~full_wins).sum()),only_full_policy=int((full_wins&~single).sum()))
    course.register(OUT/"fit-audit.json",dict(data=digest(OUT/"data.json"),nominations=digest(OUT/"nominations.json"),
                    script=digest(Path(__file__)),results=results,
                    interpretation="Single-action outcomes use actual previously measured greedy donor continuation in the same native state. Full-policy rides are new independent CPU greedy training-map episodes. These training metrics are not dev."))
    print({k:(v["rescued"],v["lost"],v["wins_first_action_only"],v["wins_full_policy"]) for k,v in results.items()},flush=True)


if __name__=="__main__":
    main()
