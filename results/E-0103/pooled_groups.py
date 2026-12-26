"""GRPO с общей выборкой нескольких карт и одинаковым числом вызовов Adam на учебную группу."""
from unittest.mock import patch
import torch

from direction_course import train as matched_control
from family_report import publish
from frontier_data import FOLDER
from group_update import VARIANT as CONTROL, fit_group
from night import key, run, verify_candidate
from objectives import logps, token_loss, update
from protocol import HERE, SEED, course, digest, read
from retry_candidates import OUT as BANK
from retry_course import BUDGETS, RetrySchedule, assess_training

OUT=HERE/"pooled-groups"
VARIANT="retry-16-groups"
WIDTH=16


def partition(paths,rng,groups):
    bins=[[] for _ in range(groups)]
    for i,path in enumerate(paths):
        order=list(range(len(path)))
        rng.shuffle(order)
        destinations=rng.sample(range(groups),groups)
        for j,t in enumerate(order):
            bins[destinations[j%groups]].append((i,t))
    for part in bins:
        rng.shuffle(part)
    return bins


def fit_pooled(learner,paths,adv,method):
    return fit_equal_groups(learner, paths, adv, method, 4, update, logps)


def fit_equal_groups(learner, paths, adv, method, width, update_fn, logps_fn):
    if width not in (4,16,32):
        raise ValueError("Expected 4, 16 or 32 rides per start")
    groups,remainder=divmod(len(paths),width)
    if method!="grpo" or not 1<=groups<=WIDTH or remainder or len(adv)!=len(paths) or not all(paths):
        raise ValueError("Expected complete equal-width GRPO groups under one frozen collector")
    stats=[]
    for _ in range(2):
        for indices in partition(paths,learner.rng,groups):
            learner.optim.zero_grad(set_to_none=True)
            usable=[(i,t) for i,t in indices if adv[i]!=0.]
            losses=clips=0.
            if not usable:
                # Preserve Adam momentum and its step count in an exactly flat block.
                for param in learner.net.parameters():
                    param.grad=torch.zeros_like(param)
            for start in range(0,len(usable),learner.cfg["batch"]):
                group=usable[start:start+learner.cfg["batch"]]
                cur,old=logps_fn(learner,[paths[i][t] for i,t in group])
                a=cur.new_tensor([adv[i] for i,t in group])
                w=cur.new_tensor([groups*len(group)/(len(paths)*len(paths[i])) for i,t in group])
                loss,clipped=token_loss("grpo",cur,old,a,w,1.)
                loss.backward()
                losses+=float(loss.detach())
                clips+=float(clipped)*len(group)
            stats.append((losses,clips/max(1,len(usable)),update_fn(learner)))
    return stats


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"endpoint-course/complete.json").exists()
    check=read(OUT/"check.json")
    assert check["driver"]==digest(HERE/"pooled_groups.py")
    reg=dict(seed=SEED,first=BUDGETS,group=4,starts=WIDTH,lr=.0001,T=.25,epochs=2,device="cuda",
        method="GRPO",origin="E-0102 GRPO",control=CONTROL,selection="unmodified retry-uniform task sampler",
        update="For M original groups, each trajectory distributes its time steps across M minibatches; two epochs, exactly 2M Adam steps. Full trajectories retain equal weights. Exact zero actor terms omitted in backprop; a fully zero batch still advances Adam.",
        clip_statistic="Fraction clipped over commands with nonzero advantage in that optimizer step.",
        extra="Repeat to best budget if mixed update surpasses 24 and same-budget full group control.",
        source=digest(FOLDER/"train.json"),tasks=digest(BANK/"candidates.json"),check=digest(OUT/"check.json"),
        code={f:digest(HERE/f) for f in ("pooled_groups.py","group_update.py","night.py","objectives.py","retry_course.py")})
    course.register(OUT/"registration.json",reg)
    pools=read(HERE/"train-pools.json")
    pools.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in pools.values() for r in pool}
    tasks={tid:rows[tid] for tid in read(BANK/"candidates.json")["labels"]}
    assert len(tasks)==720 and all("train" in r["name"] for r in rows.values())
    decision=BANK/"decisions/uniform-diagnostic.json"
    comparisons=[]
    def pair(seed,budget):
        with patch("night.fit",fit_group):
            control=matched_control(CONTROL,seed,budget,pools,rows,tasks)
        if (HERE/"verified-target.json").exists():
            return
        cfg=dict(method="grpo",group=4,seed=seed,origin="grpo",course=VARIANT,budget=budget,
                 starts_per_batch=WIDTH,family_bank=reg["source"],selection_file=decision.name,selection_sha=digest(decision))
        with patch("night.fit",fit_pooled):
            point=run(cfg,pools,rows,RetrySchedule)
        if point["dev"]>=50:
            verify_candidate(cfg,point)
            publish()
            return
        assert point["updates"]==2*point["groups"]
        failed=assess_training(HERE/"runs"/key(cfg)/str(budget),cfg,tasks)
        publish()
        comparisons.append(dict(seed=seed,budget=budget,dev=point["dev"],control=control,
                                groups=point["groups"],updates=point["updates"],wins720=len(tasks)-len(failed)))
    for b in BUDGETS:
        pair(SEED,b)
        if (HERE/"verified-target.json").exists():
            return
    gains=[r for r in comparisons if r["dev"]>max(24,r["control"])]
    if gains:
        best=max(gains,key=lambda r:(r["dev"],-r["budget"]))
        for b in BUDGETS:
            pair(SEED+1,b)
            if (HERE/"verified-target.json").exists():
                return
            if b==best["budget"]:
                break
    course.register(OUT/"complete.json",dict(comparisons=comparisons))


if __name__=="__main__":
    main()
