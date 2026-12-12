"""Замороженные продолжения от точного состояния агента после удара на учебной карте."""
from collections import Counter
import hashlib
import torch

from protocol import DONORS, HERE, course, digest, read
from policy_impl import Navigator, batch, encode


@torch.no_grad()
def trial(net,row,prefix,temperature,seed):
    generator=torch.Generator().manual_seed(seed)
    rides=[course.CourseRide(row) for _ in range(32)]
    for ride in rides:
        for action in prefix:
            assert not ride.step(int(action))[1]
    origin=rides[0].env.position
    assert len({r.view() for r in rides})==1
    active=list(range(len(rides)))
    cache={}
    first_move=set()
    ever_moved=set()
    while active:
        obs=[rides[i].view() for i in active]
        fresh=list(dict.fromkeys(o for o in obs if o not in cache))
        if fresh:
            logits=net(*batch([encode(o) for o in fresh],"cpu"))
            cache.update(zip(fresh,(logits/temperature).softmax(1).unbind()))
        actions=torch.stack([cache[o] for o in obs]).multinomial(1,generator=generator).flatten().tolist()
        keep=[]
        for i,a in zip(active,actions):
            first=rides[i].env.steps==len(prefix)
            _,done=rides[i].step(a)
            if rides[i].env.position!=origin:
                ever_moved.add(i)
                if first:
                    first_move.add(i)
            if not done:
                keep.append(i)
        active=keep
    completed=[r.record() for r in rides]
    return dict(seed=seed,n=len(rides),first_move=len(first_move),ever_moved=len(ever_moved),
                wins=sum(r["success"] for r in completed),rides=completed)


def main():
    torch.set_num_threads(1)
    net=Navigator()
    net.load_state_dict(torch.load(DONORS["grpo"],map_location="cpu",weights_only=True)["state"])
    net.eval()
    prob=read(HERE/"train-escape-probabilities.json")
    assert prob["weights"]==digest(DONORS["grpo"])
    totals={str(t):Counter() for t in (.25,.5)}
    for case in prob["cases"]:
        folder=HERE/case["source"]
        row=next(r for r in read(folder/"train.json")[case["band"]] if r["name"]==case["name"])
        original=next(r for r in read(folder/"probe"/case["band"]/"rides.json") if r["name"]==case["name"])
        prefix=original["commands"][:case["index"]]
        for t in (.25,.5):
            seed=int.from_bytes(hashlib.sha256(f"E103-escape/{case['band']}/{case['name']}".encode()).digest()[:4],"little")
            output=HERE/"escape-rollouts"/case["band"]/case["name"]/(str(t)+".json")
            if not output.exists():
                result=trial(net,row,prefix,t,seed)
                course.register(output,dict(weights=prob["weights"],prefix=prefix,temperature=t,**result))
            receipt=read(output)
            assert receipt["weights"]==prob["weights"] and receipt["prefix"]==prefix and receipt["n"]==32
            totals[str(t)].update({k:receipt[k] for k in ("n","first_move","ever_moved","wins")})
        print(case["name"],case["band"],flush=True)
    course.register(HERE/"escape-rollouts/summary.json",dict(weights=prob["weights"],cases=len(prob["cases"]),totals=totals,
                    start="saved original greedy prefix on obstacle/service training probes",device="CPU frozen evaluation"))
    print(totals,flush=True)


if __name__=="__main__":
    main()
