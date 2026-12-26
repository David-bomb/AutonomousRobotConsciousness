"""Учебный сборщик исследует другие команды при повторении точного публичного наблюдения."""
from collections import Counter
from pathlib import Path
import random

import torch

from frontier_data import FOLDER
from leader_frontier import ACTOR, OUT as SOURCE
from policy_impl import Navigator, batch, encode
from protocol import HERE, course, digest, read

OUT=HERE/"visit-sampling"


@torch.inference_mode()
def visit(net,row,tid,reference):
    envs=[course.CourseRide(row) for _ in range(9)]
    generators=[random.Random(f"E103-family28-cal/{tid}/{i}") for i in range(8)]
    used=[{} for _ in envs]
    changed_at=[None]*len(envs)
    repeat=[0]*len(envs)
    baselines=[reference["greedy"],*reference["sampled"]]
    cache={}
    active=list(range(len(envs)))
    while active:
        views=[envs[i].view() for i in active]
        fresh=list(dict.fromkeys(v for v in views if v not in cache))
        if fresh:
            logits=net(*batch([encode(v) for v in fresh],"cpu"))
            logp=(logits/.25).log_softmax(1)
            # Use ordinary calibrated float32 sampling for the baseline comparison.
            raw=(logits/.25).softmax(1).double()
            cache.update((v,(l.tolist(),p.cumsum(0).tolist())) for v,l,p in zip(fresh,logp,raw,strict=True))
        nxt=[]
        for i,v in zip(active,views,strict=True):
            scores,cdf=cache[v]
            mask=used[i].get(v,0)
            u=None if i==0 else generators[i-1].random()
            greedy=max(range(8),key=scores.__getitem__)
            ordinary=greedy if i==0 else next((a for a,p in enumerate(cdf[:-1]) if u<p),7)
            if mask:
                repeat[i]+=1
                available=[a for a in range(8) if not mask&(1<<a)]
                if i==0:
                    action=max(available,key=scores.__getitem__)
                else:
                    # Subtracting the largest available log probability keeps even
                    # the last remaining action sampleable for saturated logits.
                    import math
                    peak=max(scores[a] for a in available)
                    mass=[math.exp(scores[a]-peak) for a in available]
                    cut=u*sum(mass)
                    cumulative=0.
                    action=available[-1]
                    for a,p in zip(available,mass,strict=True):
                        cumulative+=p
                        if cut<cumulative:
                            action=a
                            break
            else:
                action=ordinary
            t=envs[i].env.steps
            if changed_at[i] is None:
                assert int(baselines[i]["commands"][t])==ordinary
                if action!=ordinary:
                    changed_at[i]=t
            after=mask | (1<<action)
            used[i][v]=0 if after==255 else after
            if not envs[i].step(action)[1]:
                nxt.append(i)
        active=nxt
    records=[env.record() for env in envs]
    for r,old,t in zip(records,baselines,changed_at,strict=True):
        if t is None:
            assert r==old
        else:
            assert r["commands"][:t]==old["commands"][:t] and r["commands"][t]!=old["commands"][t]
    return dict(records=records,first_changes=changed_at,repeated_visits=repeat)


def main():
    torch.set_num_threads(1)
    bank={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    source=read(SOURCE/"calibration-result.json")
    split=read(HERE/"module-merge/registration.json")["split"]
    pilot=split["fit"]
    rest=sorted(bank.keys()-set(pilot))
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),
        calibration=digest(SOURCE/"calibration-result.json"),weights=digest(ACTOR/"weights.pt"),pilot=pilot,confirmation=rest,
        design="Training collection only: identical original 960 native starts and nine frozen GRPO28 behavior streams as calibration. Within each episode at a repeated identical entire public view, select among commands not yet tried at that view. Reset after all eight. One greedy-order and eight T=.25 stochastic trajectories; sample proportionally among eligible commands using the same time-indexed uniform stream as each native control. No wall, goal, feasibility or service lookahead. No training gradient, episode history or action mask at evaluation.",
        rule="Run the other 840 original train maps when at least five previously unsuccessful greedy rides finish in the first 120, or the changed 1+8 collection finds at least five maps with zero successes in the earlier matched 1+8 controls. Keep the full trajectories, including any lost finishes."))
    assert len(set(pilot))==120 and len(rest)==840
    net=Navigator().eval()
    net.load_state_dict(torch.load(ACTOR/"weights.pt",map_location="cpu",weights_only=True)["state"])
    stages={}
    new={}
    for label,ids in (("pilot",pilot),("confirmation",rest)):
        c=Counter()
        for tid in ids:
            if (HERE/"verified-target.json").exists():
                return
            path=SOURCE/"calibration"/(tid+".json")
            assert digest(path)==source["labels"][tid]["tape"] and "train" in bank[tid]["name"]
            ref=read(path)
            out=OUT/label/(tid+".json")
            if not out.exists():
                course.register(out,visit(net,bank[tid],tid,ref))
            d=read(out)
            a,b=ref["greedy"],d["records"][0]
            originals=[a,*ref["sampled"]]
            alts=d["records"]
            ax=any(r["success"] for r in originals)
            bx=any(r["success"] for r in alts)
            c.update(maps=1,greedy_base=a["success"],greedy_changed=b["success"],
                     greedy_rescued=int(b["success"] and not a["success"]),greedy_lost=int(a["success"] and not b["success"]),
                     base_won_maps=int(ax),changed_won_maps=int(bx),new_maps=int(bx and not ax),lost_maps=int(ax and not bx),
                     base_wins=sum(r["success"] for r in originals),changed_wins=sum(r["success"] for r in alts),
                     commands=sum(r["steps"] for r in alts),modified=sum(v is not None for v in d["first_changes"]))
            if bx and not ax:
                new[tid]=min((r for r in alts if r["success"]),key=lambda r:(r["steps"],r["commands"]))
        stages[label]=c
        if label=="pilot":
            eligible=c["greedy_rescued"]>=5 or c["new_maps"]>=5
            course.register(OUT/"pilot-result.json",dict(counts=c,eligible=eligible))
            print("Visit pilot",dict(c),eligible,flush=True)
            if not eligible:
                break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),counts=stages,new_to_matched_control=new))
    print("Paired visit collection",stages,flush=True)


if __name__=="__main__":
    main()
