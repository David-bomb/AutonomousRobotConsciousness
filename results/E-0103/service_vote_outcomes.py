"""Сверка нужной команды в фиксированном состоянии и при езде от старта. Только train."""
from pathlib import Path
import sys
import torch

from protocol import HERE, course, digest, read
from policy_impl import batch, encode
from frontier_data import FOLDER
from service_radial47 import policy
from service_requiredtransfer194 import verify_tape
from retry_candidates import rides

PHASES={216:("voterecall49",197),217:("voterecall176",201)}
FILES=("retry_candidates","service_requiredtransfer194","service_radial47","service_voterecall49",
       "service_voterecall176","service_groupchoice","frontier_data","protocol")
STAGES=("prep8","prep32","prep128","online1024","online4096")


def setup(n,root,earlier,folder):
    cfg=read(root/"registration.json")
    assert cfg["train"]==digest(FOLDER/"train.json")
    assert cfg["driver"]==digest(HERE/("service_"+root.name+".py"))
    assert cfg["earlier"]==digest(earlier/"first-choice/result.json")
    assert cfg["cases"]==digest(root/"targets.json")
    assert cfg["steps"]==[8,32,128]and cfg["online"]==[1024,4096]
    assert read(root/"complete.json")["registration"]==digest(root/"registration.json")
    course.register(folder/"registration.json",dict(code=digest(Path(__file__)),phase=n,device="cpu",
        files={f:digest(HERE/(f+".py")) for f in FILES},train=cfg["train"],cases=cfg["cases"],
        phase_cfg=digest(root/"registration.json"),complete=digest(root/"complete.json"),source=cfg["earlier"],
        greedy={a:digest(earlier/(a+".json"))for a in cfg["weights"]},stages=STAGES,seed=cfg["seed"],
        design="Only selected train tasks and distinct preparations. At the exact input compare greedy choice with "
        "the targeted command, then drive from scratch. Partition outcomes by prefix match, chosen command, "
        "success with changed path and success after the target, comparing to single-deviation outcomes. "
        "Check each resulting tape with the physical simulator. No fitting."))


def options(root,actor,mode,ready):
    arm=actor+mode
    for level in (8,32,128):
        p=root/arm/str(level)
        yield "prep"+str(level),p,None
    for budget in (1024,4096):
        label=f"{root.name}-{arm}-32"
        x,=(x for x in ready["outcomes"]if x["origin"]==label and x["budget"]==budget)
        p=HERE/"runs"/f"grpo-g4-{label}-s{x['seed']}-elite-transfer"/str(budget)
        assert digest(p/"weights.pt")==x["weights"]
        assert read(p/"summary.json")["config"]["source_weights"]==digest(root/arm/"32/weights.pt")
        yield "online"+str(budget),p,x


def study(rows,examples,base,forced,path,stage):
    chosen=[rows[x["task"]]for x in examples]
    assert len({x["task_id"]for x in chosen})==len(examples)
    windows=[]
    for x,row in zip(examples,chosen,strict=True):
        t,step,a=x["task"],x["step"],x["action"]
        old=base[t]
        manual=forced[t,step,a]
        assert not old["success"] and manual["success"]==x["verified"]
        verify_tape(row,old)
        verify_tape(row,manual)
        assert old["commands"][step]!=str(a)
        assert manual["commands"].startswith(old["commands"][:step]+str(a))
        env=course.CourseRide(row)
        for c in old["commands"][:step]:
            assert not env.step(int(c))[1]
        windows.append(encode(env.view()))
    net=policy(path/"weights.pt","cpu").requires_grad_(False)
    fixed=net(*batch(windows,"cpu")).argmax(1).tolist()
    results=rides(net,chosen,None,0)
    events=[]
    for x,row,c,rec in zip(examples,chosen,fixed,results,strict=True):
        t,step,a=x["task"],x["step"],x["action"]
        verify_tape(row,rec)
        reached=rec["commands"].startswith(base[t]["commands"][:step])
        selected=c==a
        if reached:
            assert len(rec["commands"])>step and int(rec["commands"][step])==c
        taken=reached and selected
        success=bool(rec["success"])
        branch="early"if not reached else "refused"if not selected else "taken"
        events.append(dict(task=t,step=step,desired=a,original=int(base[t]["commands"][step]),
             verified=bool(x["verified"]),choice=c,target=selected,reached=reached,taken=taken,
             branch=branch,success=success,after=success and taken,record=rec))
    if stage.startswith("prep"):
        fit=read(path/"fit.json")
        assert len(events)==fit["cases"]
        assert sum(x["target"]for x in events)==fit["selected"]
    return events


def counts(events):
    result={k:sum(x[k] for x in events)for k in ("verified","target","reached","taken","success","after")}
    result.update(n=len(events),commands=sum(x["record"]["steps"] for x in events),
        otherwins=result["success"]-result["after"],later_fail=result["taken"]-result["after"],
        lost_prefix=result["target"]-result["taken"],rejected=result["reached"]-result["taken"])
    return result


@torch.inference_mode()
def main(n):
    torch.set_num_threads(1)
    name,index=PHASES[n]
    root=HERE/name
    earlier=HERE/f"group-retention{index}"
    dest=HERE/f"vote-outcomes{n}"
    setup(n,root,earlier,dest)
    rows={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    assert len(rows)==960 and all("train"in x["name"]for x in rows.values())
    ready=read(root/"complete.json")
    cfg=read(root/"registration.json")
    cases=read(root/"targets.json")
    history=read(earlier/"first-choice/result.json")
    results={}
    for actor,info in cases.items():
        ref=read(earlier/(actor+".json"))
        check=earlier/"first-choice"/(actor+".json")
        assert digest(check)==history["tables"][actor]["source"]
        source=read(check)
        assert source["weights"]==ref["weights"]==cfg["weights"][actor]
        forced={(t["task"],t["step"],t["action"]):t["record"]for t in source["changes"]}
        for mode in dict.fromkeys(info["arms"].values()):
            ex=info["choices"][mode]
            for stage,p,_ in options(root,actor,mode,ready):
                key=f"{actor}-{mode}-{stage}"
                f=dest/(key+".json")
                tag=p.relative_to(HERE).as_posix()
                weights=digest(p/"weights.pt")
                assert weights==read(p/"summary.json")["weights"]
                if not f.exists():
                    events=study(rows,ex,ref["records"],forced,p,stage)
                    course.register(f,dict(source=tag,weights=weights,events=events))
                item=read(f)
                assert (item["source"],item["weights"])==(tag,weights)
                c=counts(item["events"])
                results[key]=dict(actor=actor,mode=mode,stage=stage,path=tag,tape=digest(f),**c)
            print(actor,mode,len(ex),flush=True)
    by={}
    for stage in STAGES:
        by[stage]={}
        for mode in cfg["methods"]:
            obs=[x for x in results.values()if x["mode"]==mode and x["stage"]==stage]
            by[stage][mode]={k:sum(x[k]for x in obs)for k,v in obs[0].items()if isinstance(v,int)}
        print(stage,by[stage]["closest"],flush=True)
    course.register(dest/"result.json",dict(registration=digest(dest/"registration.json"),
        summaries=results,groups=by,rides=sum(t["n"]for t in results.values()),commands=sum(t["commands"]for t in results.values())))


if __name__=="__main__":
    main(int(sys.argv[1]))
