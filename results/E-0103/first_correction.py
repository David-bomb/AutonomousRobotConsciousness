"""Проверить эффект одной команды в первой точке расхождения с достигнутым финишем."""
from collections import Counter, defaultdict
from pathlib import Path

import torch

from frontier_data import FOLDER
from native_success_inventory import OUT as ARCHIVE
from native_suffix_probe import PARENT
from policy_impl import Navigator, batch, encode
from protocol import HERE, course, digest, read

OUT=HERE/"first-correction"


@torch.inference_mode()
def trial(net,row,archive,t):
    envs=[course.CourseRide(row) for _ in range(2)]
    cache={}
    active=[0,1]
    decision=None
    step=0
    while active:
        views=[envs[i].view() for i in active]
        fresh=list(dict.fromkeys(v for v in views if v not in cache))
        if fresh:
            choices=net(*batch([encode(v) for v in fresh],"cpu")).argmax(1).tolist()
            cache.update(zip(fresh,choices,strict=True))
        if step==t:
            assert active==[0,1] and views[0]==views[1]
            take=int(archive["commands"][t])
            assert cache[views[0]]!=take
            decision=dict(index=t,greedy=cache[views[0]],archived=take)
        remain=[]
        for i,v in zip(active,views,strict=True):
            a=cache[v]
            if t is None or step<t:
                assert a==int(archive["commands"][step])
            if i==1 and step==t:
                a=decision["archived"]
            if not envs[i].step(a)[1]:
                remain.append(i)
        active=remain
        step+=1
    baseline,changed=(e.record() for e in envs)
    if t is None:
        assert baseline==changed and all(baseline[k]==archive[k] for k in baseline)
    else:
        assert baseline["commands"][:t]==changed["commands"][:t]==archive["commands"][:t]
        assert baseline["commands"][t]!=changed["commands"][t]==archive["commands"][t]
    return dict(baseline=baseline,changed=changed,decision=decision)


def main():
    torch.set_num_threads(1)
    data=read(ARCHIVE/"trace-consistency.json")
    best=read(ARCHIVE/"success-inventory.json")["best"]
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    weights=PARENT/"weights.pt"
    assert digest(weights)==data["weights"]
    course.register(OUT/"registration.json",dict(train=digest(FOLDER/"train.json"),weights=digest(weights),
       traces=digest(ARCHIVE/"success-inventory.json"),mismatches=digest(ARCHIVE/"trace-consistency.json"),code=digest(Path(__file__)),
       design="For all 428 archived own native successes, run greedy policy from actual A. In paired ride replace exactly the first greedy command differing from the shortest observed genuine winning tape with that recorded action. Greedy from its own blind view thereafter. No intervention on the 73 identical tapes. Contrast fixes, losses, unchanged outcomes and full native returns. Training maps only."))
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    counts=Counter()
    family=defaultdict(Counter)
    for tid,info in data["cases"].items():
        file=OUT/"pairs"/(tid+".json")
        if not file.exists():
            course.register(file,trial(net,tasks[tid],best[tid],info["first_difference"]))
        pair=read(file)
        first,second=pair["baseline"],pair["changed"]
        a,b=bool(first["success"]),bool(second["success"])
        for c in (counts,family[tasks[tid]["family"]]):
            c.update(maps=1,actual_changes=int(pair["decision"] is not None),baseline_wins=int(a),changed_wins=int(b),
                     improved=int(b and not a),lost=int(a and not b),both=int(a and b),neither=int(not a and not b),
                     baseline_commands=first["steps"],changed_commands=second["steps"])
    assert counts["actual_changes"]==355
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,by_family=family))
    print(dict(counts),flush=True)


if __name__=="__main__":
    main()
