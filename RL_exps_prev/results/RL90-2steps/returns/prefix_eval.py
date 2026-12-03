"""Return of single frozen interventions at held-out common prefixes of train trajectories."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from trips import HERE,Environment,Level,MOVES,banks,pair
from scorer import make_override

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("output")
    ap.add_argument("--offset",type=int,required=True)
    ap.add_argument("--n",type=int,required=True)
    ap.add_argument("--configs",nargs="+",required=True)
    args=ap.parse_args()
    maps={r["geometry"]:r for r in banks("fit")}
    path=HERE/args.source
    records=[json.loads(s) for s in path.read_bytes().splitlines()][args.offset:args.offset+args.n]
    policies={name:make_override(name) for name in args.configs}
    count=Counter()
    stats={name:Counter() for name in policies}
    raw=[]
    for rec in records:
        r=maps[rec["geometry"]]
        pts={s["step"]:s for s in rec["branches"]}
        if not pts:
            continue
        env=Environment(Level.parse("\n".join((r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]))))
        hist=(None,None)
        for i,m in enumerate(rec["baseline"]["actions"]):
            v=env.view
            if i in pts:
                q=pts[i]
                own=q["own"]
                base=q["outcomes"][str(own)][0]=="SUCCESS"
                available=[out[0]=="SUCCESS" for out in q["outcomes"].values()]
                count["prefixes"]+=1
                count["potential_gains"]+=not base and any(available)
                count["potential_losses"]+=base and not all(available)
                result={}
                for name,fn in policies.items():
                    alt=fn(v,hist,own)
                    win=q["outcomes"][str(alt)][0]=="SUCCESS"
                    stats[name]["gains"]+=win and not base
                    stats[name]["losses"]+=base and not win
                    stats[name]["changed"]+=alt!=own
                    result[name]=[alt,win]
                raw.append([r["name"],i,own,base,result])
            if i>=max(pts):
                break
            env.step(MOVES[int(m)])
            hist=pair(v)
    result=dict(source=path.name,source_sha256=sha256(path.read_bytes()).hexdigest(),offset=args.offset,
                maps=len(records),counts=dict(count),policies={k:dict(z) for k,z in stats.items()})
    (HERE/(args.output+".json")).write_text(json.dumps(result,indent=2))
    (HERE/(args.output+".jsonl")).write_text("".join(json.dumps(v,separators=(",",":"))+"\n" for v in raw))
    print(result,flush=True)
if __name__=="__main__":
    main()
