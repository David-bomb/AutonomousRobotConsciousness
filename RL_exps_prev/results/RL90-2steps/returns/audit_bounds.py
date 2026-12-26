"""Check every lower bound against the real train graph and full-information reachability."""
import argparse
from collections import Counter
import json
from oracle_gap import field
from trips import HERE,ROOT,Environment,Level,MOVES,Status,banks,pair,np
from maze.grid import destination
from bounds import bounds,mission_possible
from scorer import viable

def run(raw):
    table={r["geometry"]:r for r in banks("fit")}
    oracle={(z["name"],z["step"]):z for s in raw.with_suffix(".oracle.jsonl").read_bytes().splitlines() if (z:=json.loads(s))}
    counts=Counter()
    save=[]
    for line in raw.read_bytes().splitlines():
        rec=json.loads(line)
        row=table[rec["geometry"]]
        points={p["step"]:p for p in rec["branches"]}
        if not points:
            continue
        grid=row["grid"]
        env=Environment(Level.parse("\n".join((row["name"],f'{row["fuel"]} {row["health"]}',*grid))))
        ids=[env.level.goal,*env._services]
        fields=[field(grid,site) for site in ids]
        truth_inter=np.asarray([[d[p] for d in fields] for p in ids])
        hist=(None,None)
        for i,action in enumerate(rec["baseline"]["actions"]):
            v=env.view
            if i in points:
                q=points[i]
                old=viable(v,hist)
                certain=mission_possible(v,hist)
                first,inter=bounds(v,hist)
                assert (inter<=truth_inter).all()
                geo=oracle[(row["name"],i)]
                counts["prefixes"]+=1
                if old[int(action)] and not certain[int(action)]:
                    counts["incumbent_new_rejection"]+=1
                    counts["newly_rejected_with_surviving_alternative"]+=any(out[0]=="SUCCESS" for out in q["outcomes"].values())
                for a,outcome in q["outcomes"].items():
                    idx=int(a)
                    pos=destination(grid,env.position,MOVES[idx])
                    truth=np.asarray([1+d[pos] for d in fields])
                    assert (first[idx]<=truth).all(),(row["name"],i,idx,first[idx],truth)
                    assert geo["lengths"][a] is None or certain[idx],(row["name"],i,idx,geo)
                    counts["actions"]+=1
                    counts["old_rejected"]+=not old[idx]
                    counts["new_rejected"]+=not certain[idx]
                    counts["clairvoyant_impossible"]+=geo["lengths"][a] is None
                    counts["stronger_rejection"]+=old[idx] and not certain[idx]
                save.append(dict(name=row["name"],step=i,valid=certain.tolist()))
            if i>=max(points):
                break
            env.step(MOVES[int(action)])
            hist=pair(v)
    raw.with_suffix(".bounds.json").write_text(json.dumps(dict(counts=dict(counts),states=save),default=int))
    print({k:int(v) for k,v in counts.items()},flush=True)
if __name__=="__main__":
    import sys
    for name in sys.argv[1:]:
        run(HERE/name)
