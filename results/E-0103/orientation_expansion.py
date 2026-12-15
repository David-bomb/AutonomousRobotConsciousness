"""Подтвердить разведку в восьми ориентациях на оставшихся исходных учебных картах."""
from collections import Counter, defaultdict
from pathlib import Path

import torch

from frontier_data import FOLDER, shape
from native_success_inventory import OUT as ARCHIVE
from native_suffix_probe import PARENT
from orientation_exploration import OUT, action_map, collect, transformed
from policy_impl import Navigator
from protocol import course, digest, read


def main():
    torch.set_num_threads(1)
    pilot=read(OUT/"probe-result.json")
    assert pilot["expand"] and pilot["registration"]==digest(OUT/"registration.json")
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    old=read(ARCHIVE/"success-inventory.json")["best"]
    pilot_ids=read(OUT/"registration.json")["ids"]
    remaining=sorted(set(tasks)-set(old)-set(pilot_ids))
    assert len(remaining)==452
    weights=PARENT/"weights.pt"
    reg=dict(seed_scheme="E103-orient/<native task ID>/<trial 0 through 31> in both arms",pilot=digest(OUT/"probe-result.json"),
             script=digest(Path(__file__)),collector=digest(Path(__file__).with_name("orientation_exploration.py")),
             train=digest(FOLDER/"train.json"),weights=digest(weights),ids=remaining,
             protocol="All remaining 452 previously unsolved native training parents. Matched 32 episodes each arm. Identity orientation shares four exact control episodes. Check every nonidentity winning tape by physical replay on original map. Preserve per-arm failures and returns.",
             expansion_rule="Report independent confirmation on 452 separate from the 80-map pilot. Preserve the union of genuinely solved training maps from both arms. Consider a separate training-bank extension only if at least 50 new native parents in total across at least four families and the preparation method shows promise in its own registered training evaluation.")
    course.register(OUT/"expansion-registration.json",reg)
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    totals=Counter()
    by_family=defaultdict(Counter)
    new={}
    for tid in [*remaining,*pilot_ids]:
        row=tasks[tid]
        is_pilot=tid in pilot["cases"]
        path=OUT/("probe" if is_pilot else "expansion")/(tid+".json")
        if not path.exists():
            native=collect(net,row,[f"E103-orient/{tid}/{i}" for i in range(32)])
            records=list(native[:4])
            verified=[dict(orientation=0,trial=i,native=r) for i,r in enumerate(native[:4]) if r["success"]]
            for ori in range(1,8):
                mirror,turns=divmod(ori,4)
                other=transformed(row,turns,bool(mirror))
                assert shape(other["grid"])==row["geometry"] and "train" in row["name"]
                tapes=collect(net,other,[f"E103-orient/{tid}/{ori*4+j}" for j in range(4)])
                mapping=action_map(turns,bool(mirror))
                for j,t in enumerate(tapes):
                    if not t["success"]:
                        continue
                    env=course.CourseRide(row)
                    for i,a in enumerate(t["commands"],1):
                        assert env.step(mapping.index(int(a)))[1]==(i==t["steps"])
                    genuine=env.record()
                    assert all(genuine[k]==t[k] for k in ("status","actual_return","shortest","bumps","steps","refuels","repairs"))
                    verified.append(dict(orientation=ori,trial=j,native=genuine))
                records.extend(tapes)
            course.register(path,dict(task=tid,control=native,oriented=records,certified=verified))
        data=read(path)
        assert data["task"]==tid and tid not in old
        nat,rot=data["control"],data["oriented"]
        assert len(nat)==len(rot)==32
        wc=sum(r["success"] for r in nat)
        wo=sum(r["success"] for r in rot)
        assert wo==len(data["certified"])
        if not is_pilot:
            for c in (totals,by_family[row["family"]]):
                c.update(maps=1,control_solved=int(wc>0),oriented_solved=int(wo>0),both=int(wc>0 and wo>0),
                         control_only=int(wc>0 and not wo),oriented_only=int(wo>0 and not wc),
                         control_wins=wc,oriented_wins=wo,control_commands=sum(r["steps"] for r in nat),
                         oriented_commands=sum(r["steps"] for r in rot),shared_commands=sum(r["steps"] for r in nat[:4]),
                         verified_commands=sum(r["native"]["steps"] for r in data["certified"] if r["orientation"]))
        options=[(r["steps"],r["commands"],"control",j,r) for j,r in enumerate(nat) if r["success"]]
        options.extend((v["native"]["steps"],v["native"]["commands"],"oriented",j,v["native"]) for j,v in enumerate(data["certified"]))
        if options:
            _,_,arm,trial,win=min(options,key=lambda x:x[:4])
            assert win["name"]==row["name"] and win["shortest"]==row["feasible_length"]
            new[tid]=dict(family=row["family"],phase="pilot" if is_pilot else "confirmation",arm=arm,entry=trial,
                          source=digest(path),native=win)
    assert totals["maps"]==452 and len(new)==totals["control_solved"]+totals["oriented_only"]+pilot["totals"]["control_solved"]+pilot["totals"]["oriented_only"]
    course.register(OUT/"expansion-result.json",dict(registration=digest(OUT/"expansion-registration.json"),confirmation=totals,
           by_family=by_family,new_native_wins=new,original_native_solved=len(old),total_after_archive=len(old)+len(new)))
    print("New independent maps",dict(totals),"all new solved",len(new),"union",len(old)+len(new),flush=True)


if __name__=="__main__":
    main()
