"""Последствия повторения редких удачных команд на всех 960 родительских стартах train."""
from pathlib import Path
import sys
import torch

from protocol import HERE, course, digest, read
from frontier_data import FOLDER
from service_radial47 import policy
from service_requiredtransfer194 import verify_tape
from retry_candidates import rides
from service_vote_outcomes import PHASES
import service_postwake48 as wake
import service_post49 as drop
import service_postrecall49 as recall
import service_post176 as turn

FILES=("service_postwake48","service_post49","service_postrecall49","service_post176","service_vote_outcomes",
       "retry_candidates","service_requiredtransfer194","service_radial47","frontier_data","protocol")


def references(actor):
    if actor=="original":
        return wake.SOURCE,wake.source()
    source=recall if actor=="separate" else drop if actor in ("minus50","minus100")else turn
    return source.PARENTS[actor],source.source(actor)


def register(root,dest):
    cfg=read(root/"registration.json")
    assert cfg["cases"]==digest(root/"targets.json")
    assert cfg["train"]==digest(FOLDER/"train.json")
    prior=read(root/"nominations.json")["nominees"]
    updated={actor:prior[f"{root.name}-{actor}closest-32"]["weights"]for actor in cfg["weights"]}
    course.register(dest/"registration.json",dict(code=digest(Path(__file__)),device="cpu",train=cfg["train"],
        methods={k:digest(HERE/(k+".py"))for k in FILES},initial=cfg["weights"],updated=updated,
        lesson=digest(root/"registration.json"),pairs=cfg["cases"],preparation=digest(root/"nominations.json"),
        design="Full frozen greedy train replay after 32 updates to fit nearest known sufficient deviation. "
        "Compare by matched parent identity to original greedy tapes, separating chosen and other train maps. "
        "No updates. Verify physical outcomes on every new and old tape."))


def summary(rows,before,after,selected):
    result=dict(old=0,new=0,gained=0,lost=0,changed=0,wins_changed=0,other_gains=0,trained_gains=0,
                trained=len(selected),count=len(rows),steps=0,original_steps=0)
    for row,b,c in zip(rows,before,after,strict=True):
        assert row["name"]==b["name"]==c["name"]and "train"in row["name"]
        verify_tape(row,b)
        verify_tape(row,c)
        shown=row["task_id"]in selected
        assert not shown or not b["success"]
        moved=b["commands"]!=c["commands"]
        if not moved:assert b==c
        result["changed"]+=int(moved)
        result["old"]+=b["success"]
        result["new"]+=c["success"]
        result["steps"]+=c["steps"]
        result["original_steps"]+=b["steps"]
        result["wins_changed"]+=int(moved and b["success"]and c["success"])
        result["lost"]+=int(b["success"]and not c["success"])
        if c["success"]and not b["success"]:
            result["gained"]+=1
            result["trained_gains"if shown else "other_gains"]+=1
    assert result["new"]==result["old"]+result["gained"]-result["lost"]
    return result


@torch.inference_mode()
def main(n):
    torch.set_num_threads(1)
    root=HERE/PHASES[n][0]
    dest=HERE/f"vote-train{n}"
    register(root,dest)
    spec=read(dest/"registration.json")
    data=read(root/"targets.json")
    info={}
    for actor,labels in data.items():
        assert labels["arms"]["closest"]=="closest"
        folder=root/(actor+"closest")/"32"
        assert spec["updated"][actor]==digest(folder/"weights.pt")
        parent,(rows,old)=references(actor)
        assert spec["initial"][actor]==digest(parent/"weights.pt")
        assert len(rows)==len(old)==960 and len({x["task_id"]for x in rows})==960
        selected={x["task"]for x in labels["choices"]["closest"]}
        assert selected<={x["task_id"]for x in rows}
        net=policy(folder/"weights.pt","cpu").requires_grad_(False)
        receipts={}
        after=[]
        for start in range(0,len(rows),24):
            target=dest/actor/f"{start:04d}.json"
            if not target.exists():
                records=rides(net,rows[start:start+24],None,0)
                course.register(target,dict(weights=spec["updated"][actor],records=records))
            block=read(target)
            assert block["weights"]==spec["updated"][actor]
            after.extend(block["records"])
            receipts[target.name]=digest(target)
            if start%240==0:print(actor,start,flush=True)
        metrics=summary(rows,old,after,selected)
        info[actor]=dict(counts=metrics,files=receipts)
        print(actor,metrics,flush=True)
    total={k:sum(data["counts"][k]for data in info.values())for k in metrics}
    course.register(dest/"result.json",dict(registration=digest(dest/"registration.json"),actors=info,total=total))
    print("total",total,flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
