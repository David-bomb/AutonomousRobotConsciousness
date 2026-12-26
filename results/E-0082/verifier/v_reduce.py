"""V82-AUDIT-1. Compare production reduction with exhaustive public policies."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent),str(ROOT/"results/E-0018"),str(ROOT)]
import policy_impl as actual


def exhaustive(values, labels):
    """Direct enumeration of maps key -> intent; all world/resource rows have equal mass."""
    groups = sorted(set(labels))
    denomin = values.shape[0]*values.shape[1]
    best = -float("inf")
    shared = values.mean(axis=(0,1))
    for rule in product(range(8),repeat=len(groups)):
        if len(set(rule)) > 2:
            continue
        subtotal = sum(values[i,:,rule[groups.index(k)]].sum() for i,k in enumerate(labels))
        value = subtotal / denomin - (0.03 if len(set(rule)) == 2 else 0)
        best = max(best,value)
    return max(shared),best,values.max(axis=-1).mean()


def tables():
    cases = {}
    for name,labels,required in (
        ("constant_key",(0,0,0,0),(0,1,2,3)),
        ("unequal_keys",(0,1,1,1),(0,1,1,1)),
        ("three_signals",(0,1,2),(0,1,2)),
        ("aliased_types",(0,0,1,1),(0,2,1,3)),
        ("equal_candidates",(0,1),(1,3))):
        u = np.zeros((len(labels),2,8,8),dtype=np.float64)
        for i,k in enumerate(required):
            u[i,:,:,k]=1
        if name == "equal_candidates":
            u[:,:,:,[0,2]]=u[:,:,:,[1,3]]
        cases[name]=(u,labels)
    u=np.zeros((2,2,8,8)); u[0,:,:,0]=.06;u[1,:,:,1]=.06
    cases["exact_cost_tie"]=(u,(0,1))
    u=np.full((3,2,8,8),-2.0)
    u[0,:,:,:]=-20;u[1,:,:,:]=2;u[2,0,:,5]=.5;u[2,1,:,7]=1.5
    cases["absorbed_and_live_reserves"]=(u,(0,1,2))
    return cases


def check():
    result={}
    for name,(u,labels) in tables().items():
        expected = exhaustive(u[:,:,0,:], labels)
        for order in (list(range(len(labels))),list(reversed(range(len(labels)))),list(range(len(labels)))*2):
            keys=np.zeros((len(order),8,6),dtype=int)
            for i,j in enumerate(order):keys[i,:,0]=labels[j]
            prod=actual.reduce_tree(u[order],keys)
            np.testing.assert_allclose(np.array([prod.opened,prod.cond,prod.upper]).T,
                                       np.tile(expected,(8,1)),atol=1e-10,rtol=0)
            for a in range(8):
                actions=[prod.rules[a][tuple(k)] for k in keys[:,a]]
                assert len(set(actions))<=2
                achieved=sum(u[j,:,a,b].sum() for j,b in zip(order,actions,strict=True))/(len(order)*u.shape[1])
                assert abs(achieved-.03*prod.extra[a]-expected[1])<1e-10
            if name=="exact_cost_tie": assert not any(prod.extra)
            if name=="equal_candidates": assert set(actions)=={0,2}
        result[name]=dict(open=expected[0],conditional=expected[1],oracle=expected[2],
                          keys=list(labels),second_intents=actions[:len(labels)],open_intent=int(prod.one[0]))
    return dict(source_sha=sha256(Path(actual.__file__).read_bytes()).hexdigest(),cases=result)


if __name__=="__main__":
    report=check()
    with (HERE/"V82-AUDIT-1-reduction.json").open("x",encoding="utf-8") as file:
        json.dump(report,file,indent=2)
    print(json.dumps(report))
