"""Summarize the preregistered decoder strata from the completed J02h observations."""
from common import RUNS,records,sha,write
import numpy as np


def main():
    root=RUNS/"J02h";source=root/"maps.jsonl";rows=records(source)
    if len(rows)!=400 or len({r["name"] for r in rows})!=400:raise ValueError("wrong diagnostic sample")
    groups={"all":lambda q:True,"service":lambda q:q["service"],"no_service":lambda q:not q["service"],
            "early_goal":lambda q:q["short_suffix"],"full_eight":lambda q:not q["short_suffix"]}
    results={}
    for label,selected in groups.items():
        permap=[];total=0
        for r in rows:
            qs=[q for q in r["decoder"] if selected(q)]
            if not qs:continue
            total+=len(qs)
            usable=[q for q in qs if q["predicted_mass"]>0]
            permap.append(dict(consistent=np.mean([q["consistent"] for q in qs]),
                tied=np.mean([q["ties"]>1 for q in qs]),abstained=np.mean([q["ties"]==0 for q in qs]),
                predicted_mass=np.mean([q["predicted_mass"] for q in qs]),
                action_agreement=np.mean([q["predicted_matches"] for q in usable]) if usable else None))
        mean={k:float(np.mean([m[k] for m in permap if m[k] is not None])) for k in permap[0]}
        results[label]=dict(maps=len(permap),queries=total,metrics=mean)
    write(root/"decoder-summary.json",dict(source=sha(source),groups=results))


if __name__=="__main__":main()
