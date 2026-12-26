"""Доступность первого физически успешного шага в неподвижных петлях на учебных пробах."""
from statistics import median
import torch

from protocol import DONORS, HERE, course, digest, read
from policy_impl import Navigator, batch, encode
from maze.grid import destination
from maze.interface import Move


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    net=Navigator()
    net.load_state_dict(torch.load(DONORS["grpo"],map_location="cpu",weights_only=True)["state"])
    net.eval()
    observations=[]
    metadata=[]
    for source in ("service-bridge","obstacle-bridge"):
        bank=read(HERE/source/"train.json")
        for band,rows in bank.items():
            layout={r["name"]:r for r in rows}
            tape=read(HERE/source/"probe"/band/"rides.json")
            for r in tape:
                if r["success"]:
                    continue
                row=layout[r["name"]]
                ride=course.CourseRide(row)
                previous=None
                for a in map(int,r["commands"]):
                    obs=ride.view()
                    if obs==previous:
                        assert obs.moved is False
                        choices=[destination(tuple(row["grid"]),ride.env.position,m) is not None for m in Move]
                        assert any(choices) and not choices[a]
                        observations.append(encode(obs))
                        metadata.append(dict(source=source,band=band,name=row["name"],index=ride.env.steps,
                                             legal=choices,greedy=a))
                        break
                    previous=obs
                    ride.step(a)
    for begin in range(0,len(observations),32):
        logits=net(*batch(observations[begin:begin+32],"cpu"))
        for scores,meta in zip(logits,metadata[begin:begin+32]):
            assert int(scores.argmax())==meta["greedy"]
            allowed=torch.tensor(meta["legal"])
            meta["legal_probability"]={str(t):float((scores/t).softmax(0)[allowed].sum()) for t in (.25,.5,1.)}
    summary={}
    for source in ("service-bridge","obstacle-bridge"):
        cases=[m for m in metadata if m["source"]==source]
        if cases:
            summary[source]={}
            for t in (.25,.5,1.):
                values=[m["legal_probability"][str(t)] for m in cases]
                summary[source][str(t)]=dict(n=len(values),median=median(values),below_one_percent=sum(p<.01 for p in values),
                                            at_least_one_in_16_median=median(1-(1-p)**16 for p in values))
    course.register(HERE/"train-escape-probabilities.json",dict(weights=digest(DONORS["grpo"]),source="saved training probes",summary=summary,cases=metadata))
    print(summary,flush=True)

if __name__=="__main__":
    main()
