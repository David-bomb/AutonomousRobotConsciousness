"""Распределение действий в записанной точке развилки. Только этапная валидация."""
import statistics
import torch

from protocol import HERE, course, digest, read, save
from measure import initialize
from runtime import encode,tensors
from maze.interface import Move


@torch.no_grad()
def check(folder,weights):
    rows={r["name"]:r for r in course.bank("stage")}
    rides={r["name"]:r for r in read(folder/"rides.json")}
    choices=read(folder/"service-choice.json")["choices"]
    net=initialize("grpo",95002).net
    net.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
    net.eval()
    records=[]
    for pick in choices:
        name=pick["name"]
        ride=course.CourseRide(rows[name])
        for a in rides[name]["commands"][:pick["step"]-1]:
            ride.step(int(a))
        view=ride.view()
        assert list(view.position)==pick["position"]
        scores=net(*tensors([encode(view)]))[0]
        action=int(scores.argmax())
        assert tuple(Move)[action].name==pick["chosen"]
        probs=(scores/.25).softmax(0).tolist()
        site=sum(p for m,p in zip(Move,probs) if m.name in pick["nearer_site"])
        goal=sum(p for m,p in zip(Move,probs) if m.name in pick["nearer_goal"])
        records.append(dict(name=name,stage=rows[name]["stage"],step=pick["step"],chosen=pick["chosen"],toward_site=site,toward_goal=goal))
    stats={}
    for s in (4,5):
        cases=[r for r in records if r["stage"]==s]
        stats[str(s)]=dict(n=len(cases),median_site_probability=statistics.median(r["toward_site"] for r in cases),
                           probability_below_one_percent=sum(r["toward_site"]<.01 for r in cases))
    save(folder/"choice-probabilities.json",dict(temperature=.25,weights=digest(weights),rows=records,summary=stats))
    print(folder.relative_to(HERE),stats,flush=True)


if __name__=="__main__":
    for directory in ("baselines/grpo-95002","runs/grpo-g16-grpo-s95002/65536"):
        root=HERE/directory
        check(root/"stage",root/"weights.pt")
