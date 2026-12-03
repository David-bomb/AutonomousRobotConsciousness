"""Drive real environments from A using the public model entry point, preserving normal sensor history."""
from common import HERE,env,step,Status,read,write,sha
from controller import load
from collections import Counter
import json
import numpy as np

def main():
    fr=read(HERE/"freeze.json");primary=fr["primary"];model=load();explicit=load()
    counts=Counter();stages={}
    for stage in ("hold-1","hold-2"):
        rows=[json.loads(line) for line in (HERE/(stage+".jsonl")).read_bytes().splitlines()]
        totals=Counter()
        for row in rows:
            record=read(HERE/("trips-"+stage)/(row["name"]+".json"))
            saved=record["routes"][record["chosen"][primary]]
            e=env(row);old=(None,None);events={u["step"]-1 for u in saved["events"]}
            for i,ch in enumerate(saved["actions"]):
                v=e.view;stateful=model.scores(v);assert len(stateful)==8 and not np.isnan(stateful).any()
                a=int(np.argmax(stateful));assert a==int(ch),(stage,row["name"],i,a,ch)
                if i<2 or i in events:
                    scores=explicit.scores(v,old)
                    assert np.array_equal(scores,stateful);totals["explicit_rows"]+=1
                old=step(e,a);totals["native_actions"]+=1
            assert e.status.name==saved["outcome"] and [list(e.position),e.fuel,e.health]==saved["end"]
            totals["finished_episodes"]+=1;totals["successes"]+=e.status is Status.SUCCESS
        stages[stage]=dict(totals);counts.update(totals)
        print(stage,totals,flush=True)
    write(HERE/"api-audit.json",dict(primary=primary,freeze=sha(HERE/"freeze.json"),stages=stages,counts=counts))
if __name__=="__main__":main()
