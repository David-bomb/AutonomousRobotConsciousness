"""Dev E-0018 only, after both tapes have been closed and matched. No selection."""
from pathlib import Path
from unittest.mock import patch

from runtime106 import ROOT, F, R, MAN, SEED, digest, strict, load_original, require_strict, pinned
from generations import require, read, bind, encode, sha, put
from check106 import inspect_branch, load_net


def outcomes(folder):
    raw=read(folder/"dev/rides.json")
    require(len(raw)==100 and len({r["name"] for r in raw})==100,"Dev bank mismatch")
    return {r["name"]:r for r in raw}


def delta(old,new):
    require(old.keys()==new.keys(),"Different maps")
    return dict(old=sum(r["success"] for r in old.values()),
        gained=[k for k in old if new[k]["success"] and not old[k]["success"]],
        lost=[k for k in old if old[k]["success"] and not new[k]["success"]],
        equal_actions=sum(v["commands"]==new[k]["commands"] for k,v in old.items()))


def main():
    proof=read(ROOT/"verification.json")
    require(proof["exact_all_recorded_states"] and proof["exact_groups"],"Need matched replicas")
    torch=strict()
    engine=load_original()
    from block_restore import initial_weights
    course=engine.course
    dev=course.assess_rows("dev")
    ids={r["name"] for r in dev}
    bank=digest(pinned(R/"E-0018/data/dev.jsonl"))
    report={}
    for i,label in enumerate(("A","B")):
        log=inspect_branch(label)
        require(log.frames[-1].key==proof["heads"][i],"Confirmation not bound to this run")
        model=engine.measure.initialize("grpo",SEED).net
        for frame in log.frames:
            rec=frame.receipt
            if not rec["closed"]:
                continue
            b=str(rec["budget"])
            path=ROOT/"frozen"/label/b
            state=load_net(frame)
            network=initial_weights(state)
            bind(path/"binding.json",dict(key=frame.key,bank=bank,registration=proof["registration"],
                                          tensors=network,weight_fingerprint=rec["parts"]["net"]))
            weights=path/"weights.pt"
            raw=encode(dict(encoder="cnn",state={k:v for k,v in state.items()}))
            if not weights.exists():
                put(weights,raw)
            require(digest(weights)==sha(raw),"Changed frozen weights")
            model.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
            require(initial_weights(model.state_dict())==network,"Wrong evaluation network")
            require_strict(torch)
            with torch.no_grad(),patch.object(course,"note",lambda *a,**kw:None):
                summary=course.evaluate(model,dev,path/"dev",weights)
            table=outcomes(path)
            require(table.keys()==ids and sum(v["success"] for v in table.values())==summary["successes"],"Counts")
            item=dict(end=rec["end"],tensors=network,weight=digest(weights),tape=digest(path/"dev/rides.json"),
                successes=summary["successes"],actions=sum(r["steps"] for r in table.values()),
                status=summary["status"])
            if label=="A":
                comparisons={}
                for name,old in MAN["runs"].items():
                    if any(row["threshold"]==rec["budget"] for row in old["closed"]):
                        old_path=F/"runs"/name/b
                        pinned(old_path/"dev/rides.json")
                        comparisons[name]=delta(outcomes(old_path),table)
                report[b]=dict(strict=item,vs_archive=comparisons)
            else:
                require(report[b]["strict"]==item,"Replica dev mismatch")
            print(label,b,item["successes"],item["actions"],flush=True)
    bind(ROOT/"dev.json",dict(driver=digest(Path(__file__)),verification=digest(ROOT/"verification.json"),
         bank=bank,no_selection=True,paired=report))


if __name__=="__main__":
    main()
