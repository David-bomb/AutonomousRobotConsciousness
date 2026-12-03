"""Check the soundness of the new path-length exclusion against actual train transitions."""
import argparse
from collections import Counter
import json
from shared import HERE,MOVES,clone,make_env,rows,pair,truth_kind
from feasible import masks
from fit import read

def run(inputs):
    summary={};counterexamples=[]
    for bank,file,mode in inputs:
        maps={r["geometry"]:r for r in rows(bank)[0]};c=Counter()
        for rec in read(file):
            lookup={b["step"]:b for b in rec["branches"]}
            if not lookup:continue
            env=make_env(maps[rec["geometry"]]);h=(None,None)
            acts=rec["prefix"] if mode=="teacher" else rec["baseline"]["actions"]
            for step in range(max(lookup)+1):
                v=env.view
                if step in lookup:
                    kind=truth_kind(env);target=int(kind=="F")
                    d=pair(v)[target];stock=2*v.health if target else v.fuel
                    if 0<=stock-d<=1:
                        viable,detail=masks(v,h,kind);c["states"]+=1
                        for key,q in lookup[step]["outcomes"].items():
                            a=int(key);child=clone(env);child.step(MOVES[a]);actual=pair(child.view)[target]
                            if actual<=stock-1:
                                if not detail[a,2+actual-d]:
                                    c["wrong_distance_exclusions"]+=1
                                    counterexamples.append(dict(source=file,map=rec["name"],step=step,action=a,current=d,actual=actual,support=detail[a].tolist()))
                                c["actually_reachable_distances"]+=1
                            if not viable[a]:
                                if q["status"]=="SUCCESS":
                                    c["wrong_finish_exclusions"]+=1
                                    counterexamples.append(dict(source=file,map=rec["name"],step=step,action=a,status=q["status"]))
                                c["impossible_actions"]+=1
                            c["actions"]+=1;c["physical_finishes"]+=q["status"]=="SUCCESS"
                if step<len(acts):env.step(MOVES[int(acts[step])]);h=pair(v)
        summary[file]=dict(c)
    (HERE/"proof-audit.json").write_text(json.dumps(summary,indent=2));print(summary,flush=True)
    (HERE/"proof-counterexamples.json").write_text(json.dumps(counterexamples,indent=2))

if __name__=="__main__":
    run([("fit","fit-branches.jsonl","wave4"),("large","teacher-branches.jsonl","teacher")])
