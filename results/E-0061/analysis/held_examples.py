"""Прикладные контрпримеры на сохранённых H03; публичное наблюдение не симулируется."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
runs=root/"runs"
with (runs/"H01/index.jsonl").open(encoding="utf-8") as f:
    rows=sorted((r for s in f if (r:=json.loads(s))["role"]=="held"),key=lambda r:r["file"])
names=json.loads((runs/"H03/pair-maps.json").read_bytes())
assert names==[r["name"] for r in rows]
state_base=np.r_[0,np.cumsum([r["states"] for r in rows])]
with np.load(runs/"H03/pair-results.npz") as x:
    m=x["meta"];episodes=x["episode"]
    ordinary=(m[:,6]==0)&(m[:,7]==0)&(m[:,8]==0)
    cases={"action_sensitive_detour":ordinary&x["eligible"]&(x["A"]==1)&(x["A_other_action"]==0)&(x["closer_goal"]==0),
           "long_horizon_counterexample":ordinary&(m[:,1]==32)&(x["closer_goal"]==1)&(x["A"]==0)}
    result={}
    for name,pick in cases.items():
        ids=sorted(np.flatnonzero(pick),key=lambda j:(names[episodes[j]],int(m[j,0]),int(m[j,1])))
        if not ids:result[name]=None;continue
        j=ids[0];ei=episodes[j];z=m[j];width=int(z[13])
        record=dict(name=names[ei],step=int(4*(z[0]-state_base[ei])),horizon=int(z[1]),interval=int(z[2]),
            radius=int(z[3]),position=z[11:13].tolist(),future=[int(z[4]%width),int(z[4]//width)],
            foil=[int(z[5]%width),int(z[5]//width)],distances_to_goal=z[9:11].tolist(),action=int(x["action"][j]),
            other=int(x["other"][j]),score=float(x["A"][j]),other_score=float(x["A_other_action"][j]),
            goal_proximity=float(x["closer_goal"][j]),source=rows[ei]["file"],pair_id=int(j),eligible_pairs=len(ids))
        assert int(rows[ei]["moves"][record["step"]])==record["action"]
        result[name]=record
out=runs/"H03-examples";out.mkdir(exist_ok=False)
(out/"examples.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
