"""Evaluate a fresh frozen CPU student on the observations of one successful T01 teacher."""
from core42 import BlindView, MOVES, Policy, Status, make, model


def replay(job):
    case,record,path,free_moves=job
    teacher=record["winner"]
    env=make(case)
    actor=Policy(model(path))
    changes={s for s,j in teacher["schedule"][1:]}
    first_switch=min(changes) if changes else None
    predicted=[]
    for ch in teacher["moves"]:
        predicted.append(str(MOVES.index(actor(BlindView.observe(env.view)))))
        env.step(MOVES[int(ch)])
    assert env.status is Status.SUCCESS and env.steps==teacher["steps"]
    reference=teacher["moves"]
    correct=[a==b for a,b in zip(predicted,reference,strict=True)]
    first=next((i for i,yes in enumerate(correct) if not yes),None)
    free_first=next((i for i,(a,b) in enumerate(zip(free_moves,reference)) if a!=b),None)
    if free_first is None and len(free_moves)!=len(reference):free_first=min(len(free_moves),len(reference))
    if free_first!=first:raise ValueError((case["name"],free_first,first))
    after=correct[first_switch+1:] if changes else []
    return dict(name=case["name"],n=len(reference),new=record["new"],
                correct=sum(correct),first_mismatch=first,switches=len(changes),
                correct_at_switch=sum(correct[i] for i in changes),
                after_switch=len(after),correct_after_switch=sum(after),
                predictions="".join(predicted))
