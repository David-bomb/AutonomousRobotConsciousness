from collections import defaultdict,Counter
import numpy as np


def diagnostic(t,view,old,info,agreed,ever):
    masks,pairs,probs,actions = info
    old_pair = (old.fuel_distance,old.repair_distance)
    current = (view.fuel_distance,view.repair_distance)
    labels = [a-b if a is not None and b is not None else None for a,b in zip(old_pair,current)]
    return dict(t=t,mask_covered=old.memory in masks,pair_covered=old_pair in pairs,
                masks=len(masks),pairs=len(pairs),hypotheses=len(masks)*len(pairs),
                sign=labels,probabilities=probs.tolist(),actions=list(actions),previous_equals_g05=agreed,
                prior_intervention=ever)


def metrics(records):
    totals = defaultdict(Counter)
    def update(key,event):
        c = totals[key]
        c["eligible"] += 1
        c["mask_covered"] += event["mask_covered"]
        c["pair_covered"] += event["pair_covered"]
        c["hypotheses_sum"] += event["hypotheses"]
        c["different_command"] += len(set(event["actions"]))>1
        probs = np.asarray(event["probabilities"])
        c["different_distribution"] += np.max(np.abs(probs[0]-probs[1]))>1e-8
        for k,truth in enumerate(event["sign"]):
            if truth is None:
                continue
            i = truth+1
            true = np.eye(3)[i]
            for scope in ("all","FR"[k]):
                c[f"{scope}_n"] += 1
                for j,mode in enumerate(("prior","conditional")):
                    c[f"{scope}_{mode}_brier_sum"] += float(np.square(probs[j,k]-true).sum())
                    c[f"{scope}_{mode}_correct"] += int(probs[j,k].argmax()==i)
    for r in records:
        for e in r["diagnostics"]:
            keys = ("all",r["family"],"prev_equal" if e["previous_equals_g05"] else "prev_different",
                    "any_prior_override" if e["prior_intervention"] else "no_prior_override")
            for key in keys:
                update(key,e)
    result = {}
    for key,c in totals.items():
        values = {k:float(v) if "brier_sum" in k else int(v) for k,v in c.items()}
        for scope in ("all","F","R"):
            n = c[f"{scope}_n"]
            if n:
                for mode in ("prior","conditional"):
                    values[f"{scope}_{mode}_brier"] = c[f"{scope}_{mode}_brier_sum"]/n
                    values[f"{scope}_{mode}_accuracy"] = c[f"{scope}_{mode}_correct"]/n
        result[key] = values
    return result
