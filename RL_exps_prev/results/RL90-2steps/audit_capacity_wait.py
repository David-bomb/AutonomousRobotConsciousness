"""Construct a reachable period-two finish where one deliberate collision aligns the repair phase."""
import json
import sys
import numpy as np

from audit_fuel_gradient import Board,Trip
from audit_station_capacity import full_physics,native
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put


def corridor(capacity):
    goal=3+2*capacity
    lane=["#"]+["."]*goal+["#"]
    lane[1]="R";lane[2]="A";lane[3]="R";lane[goal]="B"
    lane[3+capacity//2]="F";lane[3+capacity//2+capacity]="F"
    wall="#"*len(lane)
    return dict(name="phase-window-"+str(capacity),grid=[wall,"".join(lane),wall],fuel=capacity,health=1)


def main():
    row=corridor(5);b=Board(row);q=[(p,f,h,e) for p in b.table if p!=b.goal for f in range(1,6) for h in range(1,6) for e in (0,1)]
    out=native(b,q,5)
    for m in (0,1):assert np.array_equal(out[:,m],full_physics(b,5,q,bool(m)))
    state=(b.start,5,1,0);idx=q.index(state);assert out[idx,:,0].tolist()==[0,1]
    row=corridor(100);b=Board(row);state=(b.start,100,1,0)
    answer=native(b,[state],100)[0];assert answer[:,0].tolist()==[0,1]
    sys.path.insert(0,str(SURVEY))
    from clone_wave4 import env_for,MOVES
    from late_opportunities import teacher
    env=env_for(row);old=teacher.Teacher(env.level)
    assert min(old.scores(env))>=teacher.INF
    trip=Trip(b)
    commands=bytes([0]+[1]*(2*100+1))
    events=[]
    for action in commands:
        position=env.position
        trip.step(action);env.step(MOVES[action])
        assert trip.status==env.status.name and (trip.f,trip.h)==(env.fuel,env.health)
        if position==env.position or b.tiles[trip.p] in "FRB":
            events.append(dict(step=trip.n,tile=b.tiles[trip.p],fuel=trip.f,health=trip.h,moved=position!=env.position))
    assert trip.status=="SUCCESS" and trip.h==0 and trip.services["F"]==2 and trip.services["R"]==1
    record=dict(tiny_grid=corridor(5)["grid"],tiny_states=len(q),explicit_queries=len(q)*18,
                original_capacity=row,legal_only_viable=False,wait_aware_viable=True,
                previous_teacher_actions=old.scores(env_for(row)).tolist(),physical_actions=commands.hex(),events=events,
                status=trip.status,steps=trip.n,case="synthetic corridor outside the original hard-generator distribution",
                simulator=digest(HERE/"verify-wave4/review.py"))
    put(SURVEY/"station-wait-witness.json",encode(record));print(events,flush=True)


if __name__=="__main__":main()
