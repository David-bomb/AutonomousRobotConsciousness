"""Вновь проверить способность к заездам, отдельно от обычных учебных карт."""
from collections import Counter
import torch
from pathlib import Path
from service_entry46 import SOURCE
from protocol import HERE,course,digest,read,SEED
from service_leaf_training import policy
from retry_candidates import rides
from service_window_profile import observe

OUT=HERE/"extra46"
BANK=HERE/"service-skills-v1"

def rows(split):
    assert split in ("train","validation")
    src=BANK/(split+".json")
    assert digest(src)==read(BANK/"checks.json")["files"][src.name]
    data=read(src)
    return [row for group in data.values() for row in group]

def profile(row,rec):
    env=course.CourseRide(row)
    states=set()
    view=choice=offer=accepted=None
    for j,c in enumerate(rec["commands"]):
        v=env.view()
        if v not in states:
            states.add(v)
            z=observe(v,int(c))
            if view is None and z["visible"]:view=j
            if offer is None and z["near"]:offer=j
            if choice is None and not z["center"] and z["choice"]:choice=j
            if accepted is None and z["accept"]:accepted=j
        assert env.step(int(c))[1]==(j+1==rec["steps"])
    assert env.record()==rec
    return dict(view=view,offer=offer,choice=choice,accepted=accepted)

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert digest(BANK/"checks.json")==read(BANK/"registration.json")["files"]["service-skills-v1/checks.json"]
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),check=digest(BANK/"checks.json"),
        rollout=digest(HERE/"retry_candidates.py"),profile=digest(HERE/"service_window_profile.py"),
        design="Frozen 46 native greedy diagnostic on the additional service bank of phase 64. Separate train and service validation. Never use validation rows for updates. No witness files, no resource information in observations, no action modifications."))
    net=policy(actor,"cpu")
    train=rows("train")
    val=rows("validation")
    assert len(train)==1000 and len(val)==200
    assert not {x["geometry"] for x in train}&{x["geometry"] for x in val}
    for split,bank in (("train",train),("validation",val)):
        hashes={}
        by={}
        for start in range(0,len(bank),20):
            if (HERE/"verified-target.json").exists():return
            path=OUT/split/f"{start:04d}.json"
            part=bank[start:start+20]
            if not path.exists():
                result=rides(net,part,0.,SEED)
                course.register(path,[dict(ride=t,sites=profile(row,t)) for row,t in zip(part,result,strict=True)])
            hashes[path.name]=digest(path)
            for row,t in zip(part,read(path),strict=True):
                rec=t["ride"]
                assert row["name"]==rec["name"] and row["family"].startswith("svc1-")
                z=t["sites"]
                for key in ("total",row["family"],"band"+str(row["band"])):
                    by.setdefault(key,Counter()).update(maps=1,won=rec["success"],steps=rec["steps"],
                       view=int(z["view"]!=None),choice=int(z["choice"]!=None),offer=int(z["offer"]!=None),
                       accepted=int(z["accepted"]!=None),hit=rec["bumps"])
            if start%200==0:print(split,start,by["total"],flush=True)
        course.register(OUT/split/"result.json",dict(registration=digest(OUT/"registration.json"),total=by,files=hashes))
        print(split,{k:(d["won"],d["maps"]) for k,d in by.items()},flush=True)

if __name__=="__main__":main()
