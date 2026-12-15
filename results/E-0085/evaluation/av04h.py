"""Инвариантность фиксированной политики к порядку предъявления наблюдений."""
from dataclasses import fields
import gc
import sys
import time

import numpy as np
from audit85 import BANK, BR, HERE, INDEX, MOVES, Environment, Level, get, reconstruct, rows, sha, write

sys.path.insert(0,str(BR))
from addressed85 import BlindView, load_policy, torch


def read_views():
    bank=rows(BANK)
    index=rows(INDEX)
    chosen_indices=[family[0] for family in reconstruct(bank,index)["held"]]
    result=[]
    for i in chosen_indices:
        case=bank[i]
        record=index[i]
        level=Level.parse("\n".join([case["name"],f'{case["fuel"]} {case["health"]}',*case["grid"]]))
        env=Environment(level)
        n=record["samples"]
        selected=set(np.linspace(0,n-1,min(4,n)).round().astype(int))
        for t,command in enumerate(record["moves"]):
            if t%4==0 and t//4 in selected:
                result.append((case["name"],t,BlindView.observe(env.view)))
            env.step(MOVES[int(command)])
    return result


def outcome(actor,view):
    x,prior=actor.inputs(view)
    probs=actor.model(torch.from_numpy(x),torch.from_numpy(prior)).softmax(-1).numpy()
    return x.copy(),prior.copy(),probs.copy(),actor(view)


def main():
    before=time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    weight=BR/"runs/AP04/joint.pt"
    assert sha(weight)==get(BR/"runs/AP04/selection.json")["weights"]["joint"]
    keys=[f.name for f in fields(BlindView)]
    assert keys==["memory","window","position","dx","dy","fuel_distance","repair_distance","last_move","moved"]
    views=read_views()
    with torch.inference_mode():
        baseline=[]
        for _,_,view in views:
            fresh=load_policy(weight)
            baseline.append(outcome(fresh,view))
            del fresh
            gc.collect()
        permutations=[list(range(len(views))),list(reversed(range(len(views)))),
                      np.random.default_rng(85195).permutation(len(views)).tolist()]
        checks=0
        differences=[]
        actor=load_policy(weight)
        for group,order in enumerate(permutations):
            for i in order:
                name,t,view=views[i]
                actual=outcome(actor,view)
                for k,(a,b) in enumerate(zip(actual,baseline[i],strict=True)):
                    checks+=1
                    if not np.array_equal(a,b):
                        differences.append(dict(group=group,name=name,step=t,output=k))
    result=dict(fields=keys,views=len(views),maps=len({name for name,_,_ in views}),
                orders=3,checks=checks,differences=differences,weight_sha256=sha(weight),
                seconds=time.perf_counter()-before)
    write(HERE/"AV04h.json",result)
    print(result)
    assert not differences
if __name__=="__main__":
    main()

