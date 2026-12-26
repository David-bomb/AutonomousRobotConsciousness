"""First observed divergence diagnostics on an explicit selection-training bank."""
from diagnose import ROOT,HERE,Environment,Level,Move,destination
import argparse
import json

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("name")
    args=ap.parse_args()
    bank={r["geometry"]:r for l in (ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines() if (r:=json.loads(l))}
    moves=tuple(Move)
    for record in map(json.loads,(HERE/args.name).read_bytes().splitlines()):
        row=bank[record["geometry"]]
        for k,t in record["trips"].items():
            target=t["status"]=="SUCCESS"
            if target==(record["baseline"]["status"]=="SUCCESS") or k.endswith("safe"):
                continue
            env=Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))
            first,own,alt=t["changes"][0]
            prev=(None,None)
            for a in t["actions"][:first]:
                prev=env.view.fuel_distance,env.view.repair_distance
                env.step(moves[int(a)])
            v=env.view
            legal=[m for m in moves if destination(v.window,(1,1),m)]
            ds=(v.fuel_distance,v.repair_distance)
            shift=tuple(d-p if p is not None else None for d,p in zip(ds,prev))
            def describe(a):
                q=destination(v.memory,v.position,moves[a])
                return [a, v.moved and tuple(-i for i in v.last_move.value)==moves[a].value,
                        sum(v.memory[y][x]=="?" for y in range(q[1]-1,q[1]+2) for x in range(q[0]-1,q[0]+2)),
                        [env._lengths[s][q]-d for s,d in zip("FR",ds)]]
            print(k.split("@")[-1],int(target),row["name"],first,len(legal),[v.fuel-ds[0],2*v.health-ds[1]],
                  shift,describe(own),describe(alt),len(t["changes"]))
if __name__=="__main__":
    main()
