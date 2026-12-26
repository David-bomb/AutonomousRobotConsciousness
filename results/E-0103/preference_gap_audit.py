"""Ведёт ли оптимум парной функции потерь к смене жадного порядка двух действий."""
from collections import Counter
import math
from pathlib import Path
import torch

from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from policy_impl import Navigator, batch, encode
from protocol import HERE, course, digest, read
import service_decision_student
import shared_prefix_training

OUT=HERE/"preference-gap-audit"


def audit(net,tasks,cases):
    stats=Counter()
    examples=[]
    for i in range(0,len(cases),32):
        chunk=cases[i:i+32]
        views=[]
        for c in chunk:
            e=course.CourseRide(tasks[c["task"]])
            for a in c["prefix"]: assert not e.step(int(a))[1]
            views.append(encode(e.view()))
        with torch.no_grad():
            scores=(net(*batch(views,"cpu"))/.25).double()
        for c,z in zip(chunk,scores,strict=True):
            left,right=c["best"],c["worst"]
            d=c["fit_delta"]
            assert 0<d<=1 and left!=right
            gap=float(z[left]-z[right])
            target=.5+.5*d
            optimal=gap+math.log1p(d)-math.log1p(-d) if d<1 else None
            stuck=optimal is not None and optimal<=0
            x=torch.zeros((),dtype=torch.float64,requires_grad=True)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(x-gap,torch.tensor(target,dtype=torch.float64))
            grad,=torch.autograd.grad(loss,x)
            if abs(float(grad))>1e-12: assert stuck==(float(grad)>0)
            stats.update(cases=1,already_top=int(z.argmax())==left,prior_disagrees=gap<=0,
                         absolute_optimum_beats_rival=1,relative_optimum_does_not_beat_rival=stuck,
                         target_one=d==1)
            examples.append(dict(task=c["task"],prefix=c["prefix"],winner=left,rival=right,source_gap=gap,
                                 native_delta=d,optimal_relative_gap=optimal,unbounded=d==1,stuck=stuck))
    return dict(counts=stats,maps=len({c["task"] for c in cases}),examples=examples)


def main():
    torch.set_num_threads(1)
    source=PARENT/"weights.pt"
    spec=dict(code=digest(Path(__file__)),objective=digest(HERE/"shared_prefix_training.py"),donor=digest(source),
              datasets=[digest(shared_prefix_training.OUT/"result.json"),digest(service_decision_student.OUT/"result.json")],
              design="For each archived physically measured training comparison, evaluate the frozen donor on its exact public prefix. For individual relative binary-cross-entropy target (1+d)/2, the optimum student pair gap is donor gap plus log((1+d)/(1-d)); a unit difference has an unbounded positive optimum. Count how often even the exact isolated optimum retains a wrong ordering of the two commands. Verify the sign with the direct double-precision derivative at tied student logits. This is a pairwise ceiling for each isolated loss term only; report separately from actual trained eight-way choices. Absolute comparison uses the same target without donor offset.")
    course.register(OUT/"registration.json",spec)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    net=Navigator().eval()
    net.load_state_dict(torch.load(source,map_location="cpu",weights_only=True)["state"])
    summary={}
    for name,file in (("shared-groups",shared_prefix_training.OUT/"result.json"),("service-forks",service_decision_student.OUT/"result.json")):
        result=audit(net,tasks,read(file)["cases"])
        course.register(OUT/(name+".json"),result)
        summary[name]=result["counts"]
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),scores=summary))
    print("Pairwise preference gaps",summary,flush=True)


if __name__=="__main__":
    main()
