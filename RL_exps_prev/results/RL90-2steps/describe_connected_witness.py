"""Extract what the robot saw and which real first moves retain an attainable exit on each twin."""
import json
import sys
from audit_fuel_gradient import Board,Trip
from audit_station_capacity import native
from prepare_wave3 import HERE,ROOT,SURVEY,encode,put,digest
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES
from late_opportunities import teacher

def main():
    source=SURVEY/"connected-witness-audit.json";rows=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    examples=[]
    for r in json.loads(source.read_bytes())["records"]:
        alt=r["models"].get("whole_history")
        if not alt or not alt["viable"]:continue
        row=json.loads(rows[r["index"]]);other=dict(row,grid=alt["grid"]);envs=[env_for(x) for x in (row,other)]
        pair=None,None
        for a in bytes.fromhex(r["prefix"]):
            assert envs[0].view==envs[1].view
            pair=envs[0].view.fuel_distance,envs[0].view.repair_distance
            for e in envs:e.step(MOVES[a])
        v=envs[0].view;assert v==envs[1].view
        valid=[];distances=[];including_collisions=[]
        for e,example in zip(envs,(row,other)):
            oracle=teacher.Teacher(e.level);q=oracle.scores(e)
            valid.append([i for i,t in enumerate(q) if t<teacher.INF])
            b=Board(example);p=b.width*v.position[1]+v.position[0]
            distances.append(b.lengths["F"][b.table[p][r["own"]]])
            upper=native(b,[(p,e.fuel,e.health,e.steps%2)],100)[0,1,1:]
            including_collisions.append([i for i,ok in enumerate(upper) if ok])
        assert r["own"] not in valid[0] and r["own"] in valid[1]
        examples.append(dict(index=r["index"],step=r["step"],action=r["own"],actual=row["grid"],alternative=alt["grid"],
             memory=list(v.memory),position=v.position,goal=[v.position[0]+v.dx,v.position[1]+v.dy],fuel=v.fuel,
             health=v.health,previous=pair,current=[v.fuel_distance,v.repair_distance],next_fuel_distance=distances,
             physically_viable=valid,common=sorted(set(valid[0])&set(valid[1])),including_collisions=including_collisions,
             joint_even_without_limit=sorted(set(including_collisions[0])&set(including_collisions[1])),prefix=r["prefix"],suffix=alt["suffix"]))
    put(SURVEY/"connected-witness-examples-full.json",encode(dict(examples=examples,audit=digest(source))))
    print([(r["index"],r["including_collisions"],r["joint_even_without_limit"],r["next_fuel_distance"]) for r in examples],flush=True)

if __name__=="__main__":main()
