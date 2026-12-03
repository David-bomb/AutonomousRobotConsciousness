"""Verify first-door masses using two-forest counts over vertex bipartitions."""
from itertools import product
from pathlib import Path
import json
import numpy as np

arm=Path(__file__).resolve().parents[1]
original=json.loads((arm/"math-check.json").read_bytes())

def tree_count(vertices,edges):
    if len(vertices)==1:
        return 1
    order={v:i for i,v in enumerate(sorted(vertices))}
    lap=np.zeros((len(order),len(order)),int)
    for a,b in edges:
        if a==b or a not in order or b not in order:
            continue
        i,j=order[a],order[b]
        lap[i,i]+=1
        lap[j,j]+=1
        lap[i,j]-=1
        lap[j,i]-=1
    return round(np.linalg.det(lap[:-1,:-1]))

entries=[]
for row in original["records"]:
    n=row["n"]
    edges=row["edges"]
    s,t=row["source"],row["target"]
    all_nodes=set(range(n))
    rest=sorted(all_nodes-{s,t})
    total=tree_count(all_nodes,edges)
    count=np.zeros(len(edges),int)
    for sides in product((False,True),repeat=len(rest)):
        left={s}|{v for v,inside in zip(rest,sides) if inside}
        right=all_nodes-left
        ways=tree_count(left,edges)*tree_count(right,edges)
        for i,(a,b) in enumerate(edges):
            if (a==s and b in right) or (b==s and a in right):
                count[i]+=ways
    assert total==row["trees"]==int(count.sum())
    assert np.max(np.abs(count/total-row["exact"]))<1.e-12
    assert row["error"]<=1.e-8
    entries.append(dict(source=s,target=t,edges=edges,numerators=count.tolist(),denominator=total))
report=dict(comparisons=len(entries),published_max_error=original["max_error"],entries=entries)
with (arm/"evaluation/math-independent.json").open("x",encoding="utf-8") as file:
    json.dump(report,file,indent=2)
print(report["comparisons"],report["published_max_error"])
