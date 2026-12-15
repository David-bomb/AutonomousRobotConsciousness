"""Сопоставить финиши 28 и 34 по сложности карт на трёх раздельных выборках."""
from collections import Counter, defaultdict
from pathlib import Path
import torch

from achieved34_train import OUT as NEW
from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from geodesic_risk import shortest_routes
from leader_frontier import ACTOR, OUT as OLD
from policy_impl import Navigator
from protocol import DEV, HERE, SEED, course, digest, read
from retry_candidates import rides

OUT=HERE/"achieved34-profile"


def main():
    torch.set_num_threads(1)
    old=read(OLD/"calibration-result.json")
    new=read(NEW/"result.json")
    spec=dict(code=digest(Path(__file__)),new=digest(NEW/"result.json"),old=digest(OLD/"calibration-result.json"),
              train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),dev=digest(DEV),
              policies=[digest(p/"weights.pt") for p in (ACTOR,PARENT)],
              design="Same two frozen online actors compared on 960 original train maps, 40 held training geometries and released dev100, each denominator kept separate. Reuse exact native greedy action tapes. Aggregate paired retention, gains and losses by family and by geometric feasibility with original stocks. Descriptive only.")
    course.register(OUT/"registration.json",spec)
    tasks=read(FOLDER/"train.json")["native"]
    held=read(FOLDER/"probe.json")["native"]
    dev=[course.enriched(r) for r in course.assess_rows("dev")]
    old_held=read(HERE/"leader-map-profile/held-native-rides.json")
    path=OUT/"held34.json"
    if not path.exists():
        net=Navigator().eval()
        net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"])
        course.register(path,rides(net,held,0.,SEED))
    h34=read(path)
    old_train=[]
    new_train=[]
    for r in tasks:
        tid=r["task_id"]
        a=OLD/"calibration"/(tid+".json")
        b=NEW/"cases"/(tid+".json")
        assert digest(a)==old["labels"][tid]["tape"] and digest(b)==new["labels"][tid]["tape"]
        old_train.append(read(a)["greedy"])
        new_train.append(read(b)["greedy"])
    datasets=(("train",tasks,old_train,new_train),("held",held,old_held,h34),
              ("dev",dev,read(ACTOR/"dev/rides.json"),read(PARENT/"dev/rides.json")))
    output={}
    for s,rows,raw_a,raw_b in datasets:
        a={r["name"]:r for r in raw_a}
        b={r["name"]:r for r in raw_b}
        counts=defaultdict(Counter)
        assert len(rows)==len(a)==len(b) and a.keys()==b.keys()
        for row in rows:
            x=a[row["name"]]
            y=b[row["name"]]
            kind=shortest_routes(row)
            for k in ("all","family-"+row["family"],kind):
                c=counts[k]
                ox,ny=bool(x["success"]),bool(y["success"])
                c.update(maps=1,old=ox,new=ny,shared=int(ox and ny),gained=int(ny and not ox),lost=int(ox and not ny),
                         new_bumps=y["bumps"],old_bumps=x["bumps"],new_commands=y["steps"],old_commands=x["steps"])
        output[s]=counts
    assert output["dev"]["all"]["new"]==34 and output["dev"]["all"]["old"]==28
    assert output["train"]["all"]["new"]==new["totals"]["greedy"]
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),scores=output))
    print("Paired difficulty",{s:dict(v["all"]) for s,v in output.items()},flush=True)


if __name__=="__main__":
    main()
