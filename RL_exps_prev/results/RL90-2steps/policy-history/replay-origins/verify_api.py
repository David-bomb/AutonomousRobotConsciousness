"""Drive real environments from A using the public model entry point, preserving normal sensor history."""
from common import HERE,env,step,Status,read,write,sha
from controller import load
from collections import Counter
import json,os,sys,time
import numpy as np

def main(stage_only=None):
    fr=read(HERE/"freeze.json");primary=fr["primary"];model=load();explicit=load()
    counts=Counter();stages={}
    for stage in ("hold-1","hold-2"):
        if stage_only and stage_only!=stage:continue
        rows=[json.loads(line) for line in (HERE/(stage+".jsonl")).read_bytes().splitlines()]
        sealed=HERE/("api-"+stage+".json")
        if sealed.exists():
            prior=read(sealed);assert prior["freeze"]==sha(HERE/"freeze.json")
            assert all(sha(HERE/("trips-"+stage)/(name+".json"))==h for name,h in prior["inputs"])
            stages[stage]=prior["counts"];counts.update(prior["counts"]);continue
        totals=Counter();inputs=[]
        for row in rows:
            p=HERE/("trips-"+stage)/(row["name"]+".json")
            while stage_only and not p.exists():time.sleep(1)
            record=read(p);inputs.append([row["name"],sha(p)])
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
        write(sealed,dict(freeze=sha(HERE/"freeze.json"),counts=totals,inputs=inputs))
        print(stage,totals,flush=True)
    if not stage_only:write(HERE/"api-audit.json",dict(primary=primary,freeze=sha(HERE/"freeze.json"),stages=stages,counts=counts))
if __name__=="__main__":
    # The stream verifier and final aggregating command may meet on the last map.
    # The OS releases the lock even if an interrupted verifier cannot finish.
    with (HERE/"api-checker.lock").open("a+b") as lock:
        if lock.tell()==0:lock.write(b"1");lock.flush()
        lock.seek(0)
        if os.name=="nt":
            import msvcrt
            while True:
                try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);break
                except OSError:time.sleep(2);lock.seek(0)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX)
        main(*sys.argv[1:])
