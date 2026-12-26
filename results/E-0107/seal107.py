"""Read back every immutable generation and the original archive. Report actual work, inputs and model deltas."""
from pathlib import Path
from collections import Counter
import math
from core107 import H,D,MAN,MARK,ZIP,pinned,verify,digest,sha,read,pack,bind,decode,check,SPLIT
from fitting107 import registered,CHUNK,WIDTH,W_NAMES,A_NAMES,SITES,LATER
from assess107 import table,delta,contrasts


def numerical(old,now):
    import torch
    check(list(old)==list(now),"Keys")
    stats={}
    for k in old:
        d=now[k].double()-old[k].double()
        stats[k]=dict(different=int((old[k]!=now[k]).sum()),numel=d.numel(),squared=float(d.square().sum()),
             maximum=float(d.abs().max()),base=float(old[k].double().square().sum()))
    return dict(layers=stats,relative_l2=math.sqrt(sum(v["squared"] for v in stats.values())/
        sum(v["base"] for v in stats.values())),different=sum(v["different"] for v in stats.values()),
        numel=sum(v["numel"] for v in stats.values()))


def finish():
    import torch
    torch.set_num_threads(1)
    reg=registered()
    base=verify()
    check(base["archive"]==ZIP and base["manifest"]==MARK,"Archive")
    inventory={}
    def track(p):
        key=p.relative_to(H).as_posix()
        h=digest(p)
        inventory[key]=h
        return h
    for p in list(H.glob("*.py"))+list(H.glob("*.json")):
        if p.name!="complete.json":track(p)
    for name,file in (("references","consumers107"),("dependencies","consumers107"),("actual","actual107"),
                   ("W-alignment","alignment107"),("A-alignment","alignment107"),("sampling","sampling107")):
        meta=read(H/(name+".json"))
        check(meta.get("script",meta.get("code",meta.get("checked_by",meta.get("by"))))==digest(H/(file+".py")),name)
    rows=read(H/"packed.json")["banks"]
    for tag,m in rows.items():
        b=H/"banks"/tag
        check(track(b/"manifest.json")==m["sha"] and track(b/"ids.json")==m["layout"],"Layout")
        for idx,r in enumerate(read(b/"manifest.json")["shards"]):
            root=b/f"{idx:02d}.npz"
            check(track(root)==r["file"] and read(root.with_suffix(".json"))==r,"Examples")
            track(root.with_suffix(".json"))
    ids=[__import__("json").loads(line)["name"] for line in pinned(SPLIT).read_bytes().splitlines()]
    stats={}
    totals=Counter()
    for stage,labels,steps in (("W",W_NAMES,SITES),("A",A_NAMES,LATER)):
        scores=read(H/(stage+"-dev.json"))
        gate=read(H/(stage+"-checked.json"))
        alignment=read(H/(stage+"-alignment.json"))
        check(gate["verified"] and gate["registration"]==scores["registration"]==reg and scores["dev"]==digest(SPLIT)
              and gate["dev"]==digest(H/(stage+"-dev.json")) and alignment["gate"]==digest(H/(stage+"-checked.json"))
              and alignment["matching_expected_indices"],"Stage confirmation")
        hist=MAN["historical"]["W28" if stage=="W" else "A26"]
        panels={step:{} for step in steps}
        for label in labels:
            b=H/"runs"/label
            branch=gate["branches"][label]
            track(b/"closed.json")
            track(b/"run.json")
            folders={p.read_text():p.parent for p in (b/"generations").glob("*/COMMIT") if p.stat().st_size==64}
            key=branch["head"]
            prior=read(H/"W-checked.json")["branches"]["W-"+label.split("-")[1]] if stage=="A" else None
            if prior:
                check(branch["parent"]==prior["head"] and
                      branch["initial_parts"]==prior["budgets"]["8192"]["parts"],"Crossed state")
            elif label=="W-new":
                check(branch["initial_parts"]==gate["branches"]["W-old"]["initial_parts"],"D25")
            stop=steps[-1]
            count=0
            samples=0
            byte_count=0
            while key:
                p=folders[key]
                check(track(p/"receipt.json")==key and (p/"COMMIT").read_bytes()==key.encode(),"Generation changed")
                rec=read(p/"receipt.json")
                check(rec["identity"]["registration"]==reg and rec["identity"]["branch"]==label and
                      rec["step"]==stop and rec["seq"]==(stop-branch["start"])//CHUNK,"Position")
                for f,k in (("state.pt","state"),("draws.bin","draws"),("loss.bin","losses")):
                    check(digest(p/f)==rec[k],"Payload SHA")
                    byte_count+=(p/f).stat().st_size
                check((p/"draws.bin").stat().st_size==WIDTH*(p/"loss.bin").stat().st_size,"Batch width")
                samples+=(p/"draws.bin").stat().st_size//8
                if rec["closed"]:
                    check(branch["budgets"][str(stop)]["key"]==key,"Step mismatch")
                count+=1
                stop-=CHUNK
                key=rec["parent"]
            check(count==branch["generations"] and samples==branch["examples"]==branch["updates"]*96,"Updates")
            summaries={}
            for step in steps:
                k=str(step)
                fold=H/"frozen"/label/k
                old=D/hist["snapshots"][k]["path"]
                manifest=branch["budgets"][k]
                measurement=scores["scores"][label][k]
                check(track(fold/"weights.pt")==measurement["weights"] and track(fold/"dev/rides.json")==measurement["dev"]
                      and read(fold/"binding.json")["key"]==manifest["key"],"Frozen artifacts")
                for f in ("binding.json","dev/result.json","dev/plan.json"):track(fold/f)
                new=table(fold,ids)
                prior_panel=table(old,ids)
                check(delta(prior_panel,new)==measurement["vs_historical"] and
                     sum(x["success"] for x in new.values())==measurement["successes"],"Dev contrast")
                panels[step][label]=new
                original=decode(pinned(old/"weights.pt").read_bytes())["state"]
                actual=decode((fold/"weights.pt").read_bytes())["state"]
                weight_delta=numerical(original,actual)
                summaries[k]=dict(dev=measurement["successes"],weights=measurement["weights"],vs_archived_weights=weight_delta,
                    total_reward=sum(x["actual_return"] for x in new.values()),
                    first_move_changes=sum(x["commands"][:1]!=prior_panel[n]["commands"][:1] for n,x in new.items()))
                totals.update(evaluations=1,dev_episodes=100,dev_commands=measurement["commands"])
            stats[label]=dict(generations=count,examples=samples,updates=branch["updates"],source=branch["parent"],head=branch["head"],
                state_bytes_including_tapes=byte_count,points=summaries)
            totals.update(generations=count,examples=samples,updates=branch["updates"])
        for st,panel in panels.items():check(contrasts(stage,panel,ids)==scores["comparisons"][str(st)],"Pair comparison")
    check(totals["updates"]==114688 and totals["examples"]==11010048 and totals["generations"]==902,"Total accounting")
    result=dict(before=base,registration=reg,branches=stats,totals=totals,hashes=inventory)
    bind(H/"complete.json",result)
    print("verified",dict(totals),len(inventory))
if __name__=="__main__":finish()
