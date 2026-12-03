"""Exercise the preregistered ambiguity counterexamples using only literal synthetic microlevels."""
from hashlib import sha256
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]
from maze.environment import Environment, Status
from maze.levels import Level
from maze.interface import Move
from policy import BlindView

def prefix(v):
    if v.last_move is None or v.position[0]==2:
        return Move.WEST
    return Move.EAST

def make(line):
    return Environment(Level.parse("synthetic\n100 100\n"+line))

def drive(env,n):
    for _ in range(n):
        view=BlindView.observe(env.view)
        move=prefix(view)
        assert env.status is Status.RUNNING
        env.step(move)
    assert env.status is Status.RUNNING
    return BlindView.observe(env.view)

def main():
    a,b=make("FA.B"),make("F.AB")
    va,vb=drive(a,3),drive(b,2)
    assert va==vb and va.position==(2,0) and va.last_move is Move.EAST and va.moved
    assert (a.refuels,b.refuels)==(1,0) and va.fuel_distance==2 and va.repair_distance is None
    b_fuel=b.fuel
    assert drive(b,2)==vb and b.fuel==b_fuel-2
    waiting=make("FA.B")
    drive(waiting,1)
    assert waiting.position==(0,0) and waiting.refuels==1
    v1=BlindView.observe(waiting.step(Move.NORTH))
    fuel=waiting.fuel
    v2=BlindView.observe(waiting.step(Move.NORTH))
    assert v1==v2 and v1.moved is False and waiting.refuels==1 and waiting.fuel==fuel-1
    result=dict(same_view_two_starts=True,positions=[1,2],service_counts=[a.refuels,b.refuels],
                identical_after_steps=[3,2],extra_steps_to_identical_view=2,service_after_two_wall_hits=waiting.refuels,
                F_reading=va.fuel_distance,R_reading=va.repair_distance,
                fields=list(BlindView.__dataclass_fields__),physics_sha256=sha256((ROOT/"maze/environment.py").read_bytes()).hexdigest())
    with (HERE/"F76-M.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    main()
