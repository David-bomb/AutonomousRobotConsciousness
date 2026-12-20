"""Дополнительная независимая проверка E-0103/221 на CPU. Пересчитать каждый ход без кеша."""
from pathlib import Path
from collections import Counter
import sys
import torch

from protocol import DEV, HERE, course, digest, read
from policy_impl import Navigator, MOVES, encode, batch
from verify_series import evaluate
from night import key
from review_revision import original_digest
from replay_leader import checked_receipt

ROOT=HERE/"axisstart49"
REF=HERE/"runs/grpo-g4-turntune48-eachnativefull-16-s95002-elite-transfer/1024"
OUT=HERE/"service-followup/goal221"


def by_name(folder):
    records=read(folder/"dev/rides.json")
    assert len(records)==len({t["name"]for t in records})==100
    return {t["name"]:t for t in records}


def locate(tag):
    if tag=="online":
        verified=read(HERE/"verified-target.json")
        cfg=verified["cfg"]
        assert cfg["method"]=="grpo"and cfg["origin"].startswith("axisstart49-")
        name=key(cfg)
        assert Path(name).name==name and "/"not in name
        folder=HERE/"runs"/name/str(int(cfg["budget"]))
        assert cfg==read(folder/"summary.json")["config"]
        parent=ROOT/cfg["origin"].removeprefix("axisstart49-").removesuffix("-0")/"0"
        assert cfg["source_weights"]==digest(parent/"weights.pt")
        return folder,parent,verified
    assert tag in read(ROOT/"screening.json")["distinct"] and tag.isalnum()
    return ROOT/tag/"0",REF,None


@torch.inference_mode()
def main(tag):
    torch.set_num_threads(1)
    folder,parent,online=locate(tag)
    name=folder.relative_to(HERE).as_posix()
    s=read(folder/"summary.json")
    assert s["dev"]>=50 and digest(DEV)==read(HERE/"data-check.json")["dev"]
    reg=read(ROOT/"registration.json")
    assert reg["weights"]==digest(REF/"weights.pt") and reg["driver"]==digest(HERE/"service_axisstart49.py")
    assert digest(ROOT/"registration.json")==read(ROOT/"check.json")["registration"]
    assert read(ROOT/"admission.json")["check"]==digest(ROOT/"check.json")
    receipt=read(folder/"dev-native-cpu-replay.json")
    checked_receipt(folder,s,receipt)
    rows=course.assess_rows("dev")
    stage={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"]for x in rows},"stage":set(stage)}
    assert len(rows)==len(ids["dev"])==len(ids["stage"])==100
    # E-0095 and dev use separate tasks, and every planned command is greedy.
    assert ids["dev"].isdisjoint(ids["stage"])
    assert evaluate(folder,s,ids,stage)==s["weights"]
    stage_finishes=sum(t["success"]for t in read(folder/"stage/rides.json"))
    if online is None:
        assert s["config"]["registration"]==digest(ROOT/"registration.json")
    stored=by_name(folder)
    earlier=by_name(REF)
    parent_tape=by_name(parent)
    assert stored.keys()==earlier.keys()==parent_tape.keys()==ids["dev"]
    snapshot=torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)
    assert snapshot["encoder"]=="cnn"
    net=Navigator(snapshot["encoder"]).cpu().eval()
    net.load_state_dict(snapshot["state"],strict=True)
    params=sum(p.numel()for p in net.parameters())
    assert len(MOVES)==8 and tuple(net.head[0].weight.shape)==(128,627)
    if online:
        source=torch.load(parent/"weights.pt",map_location="cpu",weights_only=True)
        changed=0
        for n,m in net.state_dict().items():
            diff=m!=source["state"][n]
            if n=="head.0.weight":
                changed=int(diff[:,623].sum())
                diff[:,623]=False
            assert not diff.any()
        assert 0<changed<=128
    else:changed=None
    categories=read(HERE/"service-analysis-20261213/definitions.json")["maps"]
    assert set(categories)==ids["dev"]
    verified={}
    # Reverse the original dev order. No memoization, no previous tape used to select commands.
    for row in reversed(rows):
        ride=course.CourseRide(course.enriched(row))
        ended=False
        while not ended:
            encoded=encode(ride.view())
            scores=net(*batch([encoded],"cpu"))
            assert scores.shape==(1,8)and torch.isfinite(scores).all()
            move=int(scores.argmax(1).item())
            _,ended=ride.step(move)
        result=ride.record()
        if result!=stored[row["name"]]:
            raise RuntimeError(f"Different command tape or outcome on {row['name']}")
        verified[row["name"]]=result
    wins={k for k,t in verified.items()if t["status"]=="SUCCESS"}
    old={k for k,t in earlier.items()if t["success"]}
    commands=sum(t["steps"]for t in verified.values())
    signature=dict(n=len(verified),dev=len(wins),weights=digest(folder/"weights.pt"),bank=digest(DEV),
                   tape=digest(folder/"dev/rides.json"),commands=commands)
    for check in [receipt]+([online]if online else []):
        assert all(check[k]==v for k,v in signature.items())
    different=[k for k,t in verified.items()if t["commands"]!=earlier[k]["commands"]]
    detail={k:dict(previous=earlier[k]["commands"][0],first=verified[k]["commands"][0],
                   previous_status=earlier[k]["status"],status=verified[k]["status"],steps=verified[k]["steps"],
                   visits=verified[k]["services"],kind=categories[k]["kind"])for k in sorted(different)}
    report=dict(**signature,verifier=digest(Path(__file__)),phase=digest(ROOT/"registration.json"),
        source=name,reference=REF.relative_to(HERE).as_posix(),parent=parent.relative_to(HERE).as_posix(),
        confirmed=digest(folder/"dev-native-cpu-replay.json"),device="cpu",inference_calls=commands,
        all_records_equal=True,greedy=True,params=params,changed_col623=changed,stage_finished=stage_finishes,
        qualified=s["stage"],stage_skills=s["skills"],status=dict(Counter(t["status"]for t in verified.values())),
        by_type=dict(Counter(categories[k]["kind"]for k in wins)),won_commands=sum(verified[k]["steps"]for k in wins),
        bumps=sum(v["bumps"]for v in verified.values()),gained=sorted(wins-old),lost=sorted(old-wins),
        changed=detail,same_as_parent=sum(t==parent_tape[k]for k,t in verified.items()),
        new_first=sum(t["commands"][0]!=earlier[k]["commands"][0]for k,t in verified.items()))
    if online:report["verified_target"]=digest(HERE/"verified-target.json")
    assert len(verified)==100 and len(wins)==s["dev"]
    path=OUT/(tag+".json")
    if path.exists():
        saved=read(path)
        if saved.get("verifier")==original_digest(Path(__file__)):
            report["verifier"]=saved["verifier"]
    course.register(path,report)
    print(name,signature,report["status"],report["gained"],report["lost"],params,changed,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
