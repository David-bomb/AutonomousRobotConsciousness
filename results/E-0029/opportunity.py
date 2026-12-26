"""Диагностика конкретной точки по готовым меткам отложенной части T00."""
from collections import Counter
import json
from pathlib import Path
import numpy as np


OUT=Path(__file__).resolve().parent/"runs"


def main():
    index=[json.loads(s) for s in (OUT/"O01d-index.jsonl").read_text().splitlines()]
    summary=Counter()
    errors=[]
    for shard in (9,19,29,39,49):
        examples=[r for r in index if r["shard"]==shard]
        with np.load(OUT/f"o-labels-{shard:03}.npz") as data:
            arrays={k:data[k] for k in ("kind","base_t","base_a","cost","nearest","moves")}
        for i,rec in enumerate(examples):
            assert i==rec["row"] and rec["split"]=="diagnostic"
            t=rec["original_point"]
            k,base_t,base_a,cost,near,optimal=(v[i] for v in arrays.values())
            valid=(base_t>-999)&(k==k[t])
            if k[t]==0 or valid.sum()<2:
                continue
            summary["multiple"]+=1
            best=valid&(cost<=cost[valid].min()+1e-4)
            cand=np.flatnonzero(best)
            if not np.any(near[best]):
                summary["no_best_route_point_is_nearest"]+=1
            if not best[t]:
                acts=base_a.argmax(1)
                distinct=bool(np.any(acts[cand]!=acts[t]))
                disjoint=any(not np.any(optimal[t]&optimal[j]) for j in cand)
                errors.append(dict(name=rec["name"],step=rec["step"],type=int(k[t]),
                    point=rec["sites"][t],best_points=[rec["sites"][j] for j in cand],
                    gap=float(cost[t]-cost[valid].min()),old_nearest=bool(near[t]),
                    any_best_nearest=bool(np.any(near[best])),distinct_g05_commands=distinct,
                    disjoint_true_first_actions=disjoint))
                summary["base_point_suboptimal"]+=1
                summary["suboptimal_distinct_g05_commands"]+=int(distinct)
                summary["suboptimal_disjoint_true_first_actions"]+=int(disjoint)
    (OUT/"O01d-opportunities.json").write_text(json.dumps(dict(counts=summary,errors=errors),indent=2),
                                                encoding="utf-8")
    print(summary)


if __name__=="__main__":
    main()
