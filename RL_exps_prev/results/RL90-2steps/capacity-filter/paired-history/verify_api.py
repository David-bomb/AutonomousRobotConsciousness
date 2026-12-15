"""Run the four independent public score interfaces through the two cold banks."""
from collections import Counter
import json
import numpy as np
from pair_common import HERE,env,step,Status,read,write,sha
from paired import MODES,Controller

def main():
    freeze=sha(HERE/"freeze.json");report={};total=Counter()
    model={m:Controller(m) for m in MODES};explicit={m:Controller(m) for m in MODES}
    for stage in ("hold-1","hold-2"):
        counts=Counter();manifest=[]
        for raw in (HERE/(stage+".jsonl")).read_bytes().splitlines():
            row=json.loads(raw);src=HERE/("trips-"+stage)/(row["name"]+".json");rec=read(src);dst=HERE/("api-"+stage)/(row["name"]+".json")
            if dst.exists():
                prior=read(dst);assert prior["trip_sha"]==sha(src) and prior["freeze"]==freeze;counts.update(prior["counts"])
            else:
                c=Counter()
                for h,trip in rec["routes"].items():
                    labels=[m for m in MODES if rec["chosen"][m]==h];e=env(row);old=(None,None);offers={z["step"] for z in trip["offers"]}
                    for t,ch in enumerate(trip["actions"],1):
                        v=e.view
                        for m in labels:
                            q=model[m].scores(v);assert len(q)==8 and not np.isnan(q).any() and int(q.argmax())==int(ch),(stage,row["name"],m,t)
                            c["policy_action_calls"]+=1
                            if t<=2 or t in offers:
                                assert np.array_equal(q,explicit[m].scores(v,old));c["explicit_calls"]+=1
                        old=step(e,int(ch));c["native_actions"]+=1
                    assert e.status.name==trip["outcome"] and [list(e.position),e.fuel,e.health]==trip["end"]
                    c["distinct_trips"]+=1;c["policy_episodes"]+=len(labels)
                    for m in labels:c[m+"/success"]+=e.status is Status.SUCCESS
                write(dst,dict(trip_sha=sha(src),freeze=freeze,counts=c));counts.update(c)
            manifest.append([row["name"],sha(dst)])
            if len(manifest)%25==0:print("public replay",stage,len(manifest),flush=True)
        report[stage]=dict(counts=counts,records=manifest);total.update(counts)
    write(HERE/"api-audit.json",dict(methods=list(MODES),freeze=freeze,stages=report,totals=total));print("public interface",total,flush=True)
if __name__=="__main__":main()
