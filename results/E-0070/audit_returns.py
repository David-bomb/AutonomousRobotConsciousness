"""Read back registered physical command tapes and isolate actual J-service-J returns."""
from collections import Counter
import traceback
from native import HERE,RUNS,bank,environment,lines,log,read,save,sha
from policy_impl import BlindView,MOVES,Policy,base,load_head,torch
from rank import locate
from maze.environment import Status

def main():
    out=RUNS/"DPA";out.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(1)
        rows={r["name"]:r for r in bank("dev")}
        baseline=base.initial()
        head=load_head(RUNS/"DP01U/initial.pt")
        totals={}
        for phase in ("DP01U","DP01C","DP01D","DP03D","DP03C","DP03U"):
            count=Counter()
            for r in lines(RUNS/phase/"episodes.jsonl"):
                env=environment(rows[r["name"]])
                policy=Policy(head,"D",baseline)
                previous=None;events=0
                for step,a in enumerate(map(int,r["moves"]),1):
                    old=env.view
                    symbol=old.window[1][1]
                    env.step(MOVES[a])
                    stable=env.view.memory==old.memory
                    if stable and env.position==previous and symbol in "FR":
                        events+=1;count["returns"]+=1
                        if env.status==Status.RUNNING:
                            v=BlindView.observe(env.view);fld,pos,h=locate(v)
                            d=fld.options(pos,h,"D")[0];c=fld.options(pos,h,"C")[0]
                            _,p,_,_=policy.encode(v);source=int(p.argmax())
                            count["live"]+=1;count["D_kept"]+=int(d[source]);count["C_kept"]+=int(c[source])
                            log(out/"events.jsonl",dict(phase=phase,name=r["name"],step=step,position=v.position,service=symbol,
                                D=d.tolist(),C=c.tolist(),g05=source,issued_next=int(r["moves"][step]),finished=r["success"]))
                    previous=old.position if stable else None
                assert env.status.name==r["status"] and env.steps==r["steps"] and events==r["diagnostics"].get("service_return",0)
            totals[phase]=count
        save(out/"summary.json",dict(totals=totals,source_sha={p:sha(RUNS/p/"episodes.jsonl") for p in totals}))
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
if __name__=="__main__":main()
