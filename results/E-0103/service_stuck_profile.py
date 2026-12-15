"""Какие действия были возможны при первом застревании в собственной учебной ленте?"""
from collections import Counter
from pathlib import Path
from frontier_data import FOLDER
from policy_impl import MOVES
from protocol import HERE,course,read,digest
from maze.grid import destination
from native_loss_order import SOURCE, LEADER

OUT=HERE/"stuck-profile"


def degrees(v):
    ok=[i for i,m in enumerate(MOVES) if destination(v.window,(1,1),m) is not None]
    return len(ok)


def main():
    source=read(SOURCE/"result.json")
    assert digest(LEADER/"weights.pt")==read(SOURCE/"registration.json")["weights"]
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(LEADER/"weights.pt"),
        source=digest(SOURCE/"result.json"),train=digest(FOLDER/"train.json"),diagnostic="Degree of visible window at first stationary repetition in frozen train rides, no decision labels. Count observed reversals and dead-end exits in the actual 655 training successes."))
    profiles=Counter()
    successful=Counter()
    detail={}
    positive=read(HERE/"service-diagonal/traces.json")
    for x in read(FOLDER/"train.json")["native"]:
        tid=x["task_id"]
        path=SOURCE/"cases"/(tid+".json")
        assert "train" in x["name"] and source["cases"][tid]==digest(path)
        case=read(path)["base"]
        ride=course.CourseRide(x)
        previous=None
        last=None
        for i,c in enumerate(case["commands"]):
            v=ride.view()
            a=int(c)
            if v==previous:
                n=degrees(v)
                assert a==MOVES.index(v.last_move) and not v.moved and not case["success"]
                item=dict(at=i,visible_degree=n,previous=last,action=a,services="".join(ride.services))
                detail[tid]=item
                profiles["fixed"]+=1
                profiles["degree-"+str(n)]+=1
                profiles["same_as_incoming"]+=int(a==last)
                profiles["before_first_visit"]+=int(not ride.services)
                break
            previous=v
            ride.step(a)
            if ride.view().moved: last=a
        if tid not in positive: continue
        tape=read(HERE/"turn-decisions/cases"/(tid+".json"))["commands"]
        ride=course.CourseRide(x)
        prev=None
        for i,c in enumerate(tape):
            v=ride.view()
            n=degrees(v)
            ride.step(int(c))
            if ride.view().moved:
                if n==1 and i>0: successful["leaf_departures"]+=1
                if prev==ride.view().position: successful["reversals"]+=1
                if n==2 and i>0 and prev!=ride.view().position: successful["degree2_forward"]+=1
                prev=v.position
        assert ride.record()["success"]
        successful["maps"]+=1
        successful["commands"]+=len(tape)
    assert profiles["fixed"]==223 and successful["maps"]==655
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),profile=profiles,positive=successful,cases=detail))
    print(profiles,successful,flush=True)


if __name__=="__main__":
    main()
