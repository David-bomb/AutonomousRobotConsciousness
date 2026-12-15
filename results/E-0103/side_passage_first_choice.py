"""На каком наблюдении агент расходится между тесной и исходной картой при общем физическом префиксе."""
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import numpy as np
import torch

from observed_side_passages import OUT as BANK
from orientation37_transfer import PARENT
from policy_impl import batch,encode
from protocol import HERE,course,digest,read
from train_policy_drift import network

OUT=HERE/"side-passage-first-choice"
FEATURES=("memory","services","window")


@torch.inference_mode()
def trace(levels,net):
    maps=[levels[k]["row"] for k in ("native","tight")]
    rides=[levels[k]["greedy"] for k in ("native","tight")]
    sim=[course.CourseRide(m) for m in maps]
    for i,(left,right) in enumerate(zip(*(r["commands"] for r in rides))):
        assert sim[0].env.position==sim[1].env.position
        if left!=right:
            obs=[encode(s.view()) for s in sim]
            assert obs[0][1]==obs[1][1] and np.array_equal(obs[0][2][:4],obs[1][2][:4])
            assert np.array_equal(obs[0][2][71:],obs[1][2][71:])
            variants=[]
            for mask in range(8):
                local=obs[0][2].copy()
                if mask&2:
                    local[4:8]=obs[1][2][4:8]
                if mask&4:
                    local[8:71]=obs[1][2][8:71]
                variants.append((obs[mask&1][0],obs[0][1],local))
            logits=net(*batch(variants,"cpu"))
            best=logits.argmax(1).tolist()
            a,b=int(left),int(right)
            assert (best[0],best[-1])==(a,b)
            margin=(logits[:,b]-logits[:,a]).double().tolist()
            effects=[0.,0.,0.]
            for order in permutations(range(3)):
                mask=0
                for bit in order:
                    nxt=mask|(1<<bit)
                    effects[bit]+=(margin[nxt]-margin[mask])/6
                    mask=nxt
            assert abs(sum(effects)-(margin[7]-margin[0]))<1e-8
            changed=[not np.array_equal(obs[0][0],obs[1][0]),not np.array_equal(obs[0][2][4:8],obs[1][2][4:8]),
                     not np.array_equal(obs[0][2][8:71],obs[1][2][8:71])]
            return dict(kind="command",step=i+1,xy=sim[0].env.position,original=a,tight=b,
                        changed=dict(zip(FEATURES,map(bool,changed))),choices=best,margin=margin,
                        contribution=dict(zip(FEATURES,effects)),largest=FEATURES[max(range(3),key=effects.__getitem__)])
        states=[env.step(int(left))[1] for env in sim]
        if sim[0].env.position!=sim[1].env.position or states[0]!=states[1]:
            return dict(kind="physics",step=i+1,command=int(left),arrived=[s.env.position for s in sim])
    assert len(rides[0]["commands"])==len(rides[1]["commands"]) and [s.record() for s in sim]==rides
    return dict(kind="identical",steps=rides[0]["steps"])


def main():
    torch.set_num_threads(1)
    spec=dict(driver=digest(Path(__file__)),cohort=digest(BANK/"width-pairs.json"),maps=digest(BANK/"result.json"),
              source=digest(PARENT/"weights.pt"),design="For exactly the 105 train and seven held matched-width parents "
              "with identical calibrated rewards, restore the two measured native and tight episodes until the first "
              "different chosen action or first different physical transition for a shared command. Before any physical "
              "divergence, all geometry, position, goal and history fields match. For a changed command evaluate the "
              "frozen net on all eight one-step combinations of its actual memory grid, four service distances and "
              "availability features, and local window. Record the six-permutation Shapley contributions to the logit "
              "margin for the tight action over the original action. Hybrid inputs are offline explanations at one "
              "decision, never used for ride outcomes or training. Separate tight-only winners and native-only winners.")
    course.register(OUT/"registration.json",spec)
    pairs=read(BANK/"width-pairs.json")["pairs"]
    net=network(PARENT/"weights.pt")
    results={}
    stats={}
    for split,ents in pairs.items():
        counts=defaultdict(Counter)
        path_scores=read(BANK/"result.json")["scores"][split]["cases"]
        rows={}
        for tid in ents:
            if (HERE/"verified-target.json").exists():
                return
            f=BANK/split/(tid+".json")
            assert digest(f)==path_scores[tid]
            levels=read(f)["levels"]
            n,t=(levels[k]["greedy"]["success"] for k in ("native","tight"))
            label=("both" if n else "tight-only") if t else ("native-only" if n else "neither")
            r=trace(levels,net)
            rows[tid]=dict(outcome=label,**r)
            for k in (label,"all"):
                c=counts[k]
                c.update(n=1)
                c[r["kind"]]+=1
                if r["kind"]=="command":
                    c["largest-"+r["largest"]]+=1
                    for j,name in enumerate(FEATURES):
                        c["changed-"+name]+=r["changed"][name]
                        c["alone-"+name]+=r["choices"][1<<j]==r["tight"]
        stats[split]=counts
        results[split]=rows
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),stats=stats,cases=results))
    for k,c in stats.items():
        print("First width difference",k,dict(c["tight-only"]),dict(c["native-only"]),flush=True)


if __name__=="__main__":
    main()
