"""Можно ли точно воспроизвести найденные успешные ленты детерминированной функцией BlindView."""
from collections import Counter, defaultdict
from hashlib import blake2b
from pathlib import Path

import numpy as np
import torch

from frontier_data import FOLDER
from native_success_inventory import OUT
from native_suffix_probe import PARENT
from policy_impl import Navigator, batch, encode
from protocol import course, digest, read


def key(state):
    grid, geom, local = state
    h=blake2b(digest_size=24)
    for arr in (grid,np.asarray(geom,np.int32),local):
        h.update(arr.tobytes())
    return h.digest()


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    inventory=OUT/"success-inventory.json"
    best=read(inventory)["best"]
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    net=Navigator().eval()
    net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"])
    global_choices=defaultdict(Counter)
    rows={}
    total=Counter()
    by_family=defaultdict(Counter)
    for tid,record in sorted(best.items()):
        env=course.CourseRide(tasks[tid])
        states=[]
        actions=[int(a) for a in record["commands"]]
        choices=defaultdict(Counter)
        for i,a in enumerate(actions):
            state=encode(env.view())
            view=key(state)
            choices[view][a]+=1
            global_choices[view][a]+=1
            states.append(state)
            assert env.step(a)[1]==(i+1==len(actions))
        assert env.record()["actual_return"]==record["actual_return"]
        pred=[]
        for start in range(0,len(states),32):
            pred.extend(net(*batch(states[start:start+32],"cpu")).argmax(1).tolist())
        mismatches=[i for i,(a,b) in enumerate(zip(actions,pred,strict=True)) if a!=b]
        conflict=sum(len(v)>1 for v in choices.values())
        # A fixed greedy policy cannot emit two different actions at the same encoded input.
        exact = not conflict
        family=tasks[tid]["family"]
        row=dict(family=family,commands=len(actions),views=len(choices),conflicting_views=conflict,
                 local_min_action_errors=sum(sum(c.values())-max(c.values()) for c in choices.values()),
                 agreement=len(actions)-len(mismatches),first_difference=mismatches[0] if mismatches else None)
        rows[tid]=row
        for c in (total,by_family[family]):
            c.update(maps=1,exactly_representable_within_map=int(exact),donor_identical_tape=int(not mismatches),
                     actions=len(actions),agreements=row["agreement"],local_min_action_errors=row["local_min_action_errors"])
    global_result=dict(unique_views=len(global_choices),conflicting_views=sum(len(v)>1 for v in global_choices.values()),
                       minimum_action_errors=sum(sum(c.values())-max(c.values()) for c in global_choices.values()))
    assert total["actions"]==read(inventory)["counts"]["all"]["replayed_best_steps"]
    course.register(OUT/"trace-consistency.json",dict(inventory=digest(inventory),weights=digest(PARENT/"weights.pt"),
                    script=digest(Path(__file__)),global_views=global_result,totals=total,by_family=by_family,cases=rows))
    print(dict(total),global_result,flush=True)


if __name__=="__main__":
    main()
