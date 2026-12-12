"""Отличить необходимость разворота от возврата по более длинной исследованной ветви."""
from collections import Counter
from pathlib import Path
import torch

from achieved34_train import OUT as TRAIN
from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from native_first_loss import OUT as LOSS
from policy_impl import Navigator
from protocol import DEV, HERE, course, digest, read
from rollout_values import eight
from service_first_loss import Reachability, snapshot

OUT=HERE/"native-backtrack-loss"


def inspect_case(row,record,cut,net):
    k=cut["step"]-1
    ride=course.CourseRide(row)
    path=[ride.env.position]
    for c in record["commands"][:k]:
        assert not ride.step(int(c))[1]
        path.append(ride.env.position)
    env=ride.env
    state=snapshot(env)
    solver=Reachability(env.level.grid,env.level.goal,env.limit,env.health_period)
    greedy=int(record["commands"][k])
    viable=[a for a in range(8) if solver.can(solver.step(state,a))]
    positions={a:solver.step(state,a)[0] for a in range(8)}
    p=path[-1]
    prior=set(path[:-1])-{p}
    viable_spots={positions[a] for a in viable}
    immediate=path[-2] if k and p!=path[-2] else None
    reverse=next((a for a,q in positions.items() if q==immediate),None)
    assert reverse is None or reverse!=int(record["commands"][k-1])
    assert len(viable)==cut["viable_count"] and greedy not in viable
    out=dict(step=k+1,greedy=greedy,viable_count=len(viable),reverse=reverse,
             viable_reverse=reverse in viable,only_reverse=viable==[reverse],
             only_previous_cells=viable_spots<=prior,only_previous_excluding_last=viable_spots<=prior and immediate not in viable_spots,
             legal_exits=sum(q!=p for q in positions.values()),greedy_repeats=bool(k and greedy==int(record["commands"][k-1])),
             greedy_bumps=positions[greedy]==p)
    if net is not None:
        _,trial=eight(net,row,record["commands"][:k],{})
        assert trial["greedy"]==greedy and trial["rides"][greedy]==record
        rescuers=[a for a,r in enumerate(trial["rides"]) if r["success"]]
        assert set(rescuers)<=set(viable)
        out.update(rescuers=rescuers,any_rescue=bool(rescuers),reverse_rescue=reverse in rescuers,
                   previously_occupied_rescue=any(positions[a] in prior for a in rescuers),
                   previous_excluding_last_rescue=any(positions[a] in prior-{immediate} for a in rescuers),
                   actual_steps=sum(r["steps"] for r in trial["rides"]),trials=trial["rides"])
    return out


def main():
    torch.set_num_threads(1)
    source=PARENT/"weights.pt"
    spec=dict(code=digest(Path(__file__)),reference=digest(LOSS/"result.json"),actor=digest(source),
              forks=digest(HERE/"rollout_values.py"),design="Describe every first irreversible error of online34. A strict return moves to a distinct previously occupied cell; an immediate reverse undoes the last successful move only when that move immediately preceded the error. Count all physically possible rescue directions after the frozen tape. On training maps only, try every action at that point once and continue with the same greedy actor until native termination; none of these hindsight solver-selected points enter gradient data. Held and dev use only existing tape prefixes, zero new counterfactual policy rides.")
    course.register(OUT/"registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(source,map_location="cpu",weights_only=True)["state"])
    summary={}
    for split in ("held","dev","train"):
        if split=="train":
            rows=read(FOLDER/"train.json")["native"]
            records={}
        elif split=="held":
            rows=read(FOLDER/"probe.json")["native"]
            records={r["name"]:r for r in read(HERE/"achieved34-profile/held34.json")}
        else:
            rows=[course.enriched(r) for r in course.assess_rows("dev")]
            records={r["name"]:r for r in read(PARENT/"dev/rides.json")}
        c=Counter()
        for row in rows:
            if (HERE/"verified-target.json").exists(): return
            name=row["name"]
            cut=read(LOSS/split/(name+".json"))
            if cut["win"]: continue
            f=OUT/split/(name+".json")
            if not f.exists():
                tape=read(TRAIN/"cases"/(row["task_id"]+".json"))["greedy"] if split=="train" else records[name]
                course.register(f,inspect_case(row,tape,cut,net if split=="train" else None))
            x=read(f)
            c.update(failures=1,only_previous_cells=x["only_previous_cells"],only_reverse=x["only_reverse"],
                     only_previous_excluding_last=x["only_previous_excluding_last"],viable_reverse=x["viable_reverse"],
                     only_reverse_in_deadend=x["only_reverse"] and x["legal_exits"]==1,
                     only_reverse_at_junction=x["only_reverse"] and x["legal_exits"]>=3,
                     repeated_instead_of_forced_reverse=x["only_reverse"] and x["greedy_repeats"])
            if split=="train":
                c.update(physical_rides=8,commands=x["actual_steps"],any_rescue=x["any_rescue"],
                         reverse_rescue=x["reverse_rescue"],previous_cell_rescue=x["previously_occupied_rescue"],
                         previous_excluding_last_rescue=x["previous_excluding_last_rescue"])
        assert c["failures"]=={"train":681,"held":29,"dev":66}[split]
        summary[split]=c
        course.register(OUT/(split+".json"),dict(counts=c))
        print(split,c,flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),scores=summary))


if __name__=="__main__":
    main()
