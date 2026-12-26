"""Измерить, различает ли замороженная сеть полезные и вредные развороты до их обучения."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from observed_reversal_student import OUT as BANK
from policy_impl import Navigator,batch,encode
from protocol import HERE,course,digest,read

OUT=HERE/"reversal-ranking"


def area(points):
    left=[c for c in points if c["reverse_wins"]]
    right=[c for c in points if not c["reverse_wins"]]
    if not left or not right: return None
    diff=np.subtract.outer([c["gap"] for c in left],[c["gap"] for c in right])
    score=(diff>0)+.5*(diff==0)
    counts=Counter(c["task"] for c in points)
    weights=np.outer([1/counts[c["task"]] for c in left],[1/counts[c["task"]] for c in right])
    return dict(pairs=len(left)*len(right),unweighted=float(score.mean()),per_parent=float((weights*score).sum()/weights.sum()))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    source=PARENT/"weights.pt"
    spec=dict(code=digest(Path(__file__)),split=digest(BANK/"result.json"),actor=digest(source),
              design="Use only the 1002 non-tied native training forks already registered. Measure how well the frozen eight-way Navigator ranks the reverse-minus-straight logit gap across beneficial and harmful examples. Compare ordinary and equal-parent pairwise AUC separately on training and held preference parents. For descriptive coverage compute fixed upper 10%, 25%, and 50% logit-gap thresholds from training non-ties and apply to held non-ties once. Never alter actions, fit weights or infer greedy dev gains from this statistic.")
    course.register(OUT/"registration.json",spec)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    cases=read(BANK/"result.json")["cases"]
    net=Navigator().eval()
    net.load_state_dict(torch.load(source,map_location="cpu",weights_only=True)["state"])
    groups={"fit":[],"held":[]}
    for i in range(0,len(cases),32):
        chunk=cases[i:i+32]
        vecs=[]
        for c in chunk:
            e=course.CourseRide(tasks[c["task"]])
            for a in c["prefix"]: assert not e.step(int(a))[1]
            vecs.append(encode(e.view()))
        logits=net(*batch(vecs,"cpu"))/.25
        for c,z in zip(chunk,logits,strict=True):
            reverse=c["kind"]=="reverse"
            a,b=(c["best"],c["worst"]) if reverse else (c["worst"],c["best"])
            gap=float(z[a]-z[b])
            assert gap<=0 and int(z.argmax())==b
            groups["held" if c["held"] else "fit"].append(dict(task=c["task"],step=c["step"],
                    family=tasks[c["task"]]["family"],gap=gap,reverse_wins=reverse))
    stats={}
    for tag,points in groups.items():
        stats[tag]=dict(n=len(points),parents=len({c["task"] for c in points}),auc=area(points),
                        families={k:area([c for c in points if c["family"]==k]) for k in sorted({c["family"] for c in points})})
    top={}
    for p in (.1,.25,.5):
        threshold=float(np.quantile([c["gap"] for c in groups["fit"]],1-p))
        selected=[c for c in groups["held"] if c["gap"]>=threshold]
        top[str(p)]=dict(threshold=threshold,n=len(selected),beneficial=sum(c["reverse_wins"] for c in selected),
                         harmful=sum(not c["reverse_wins"] for c in selected))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),scores=stats,top=top,cases=groups))
    print("Source reversal ranking",[(k,v["auc"]) for k,v in stats.items()],top,flush=True)


if __name__=="__main__":
    main()
