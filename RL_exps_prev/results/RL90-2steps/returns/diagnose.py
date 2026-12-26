"""Train-only physical sensor and outcome at the sampled branching points."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=Path("C:/Users/David/University/Diplom")
sys.path.insert(0,str(ROOT))
from maze.environment import Environment
from maze.interface import Move
from maze.levels import Level
from maze.grid import destination

def main():
    moves=tuple(Move)
    bank={r["geometry"]:r for l in (ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines() if (r:=json.loads(l))}
    table=[]
    for line in (HERE/"branches.jsonl").read_bytes().splitlines():
        rec=json.loads(line)
        row=bank[rec["geometry"]]
        env=Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))
        points={q["step"]:q for q in rec["branches"]}
        for i,a in enumerate(rec["baseline"]["actions"]):
            if i in points:
                q=points[i]
                u=env.view
                ds=[u.fuel_distance,u.repair_distance]
                prev=[x-y for x,y in zip(ds,old)] if i else [0,0]
                signs={}
                for act,(s,_,_) in q["outcomes"].items():
                    p=destination(row["grid"],u.position,moves[int(act)])
                    signs[act]=[env._lengths[k][p]-d for k,d in zip("FR",ds)]
                own=q["outcomes"][a][0]=="SUCCESS"
                alts=[ac for ac,t in q["outcomes"].items() if (t[0]=="SUCCESS")!=own]
                if alts:
                    table.append(dict(map=rec["name"], step=i, own_win=own, stock=[u.fuel,2*u.health], distance=ds,
                                      slack=[u.fuel-ds[0],2*u.health-ds[1]],old=prev,
                                      own=signs[a],alt=[signs[ac] for ac in alts],family=row["family"],
                                      refuels=env.refuels,repairs=env.repairs))
            old=(env.view.fuel_distance,env.view.repair_distance)
            env.step(moves[int(a)])
    print("counts",Counter(r["own_win"] for r in table))
    for win in (False,True):
        print("OWN",win)
        part=[r for r in table if r["own_win"]==win]
        print("resource groups",Counter(("fuel" if r["slack"][0]<r["slack"][1] else "health",
                                         "before" if r["repairs"]+r["refuels"]==0 else "later") for r in part))
        print("incumbent sensor shift",Counter(tuple(r["own"]) for r in part))
        print("incumbent tight fuel",Counter((r["own"][0],min(5,max(-2,r["slack"][0]))) for r in part))
        print("alternative sensor shift",Counter(tuple(a) for r in part for a in r["alt"]))
    (HERE/"fit-disagreements.json").write_text(json.dumps(table,indent=1))
if __name__=="__main__":
    main()
