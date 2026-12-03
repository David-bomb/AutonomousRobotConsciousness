"""Проверить авторские снимки и все установленные зависимости до отдельного dev-повтора."""
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from repeat_dev import RESULTS,ROOT,OBS_HASH,DEV_HASH,sha,save,rows,keyed

def read(p):
    return json.loads(p.read_bytes())

def evidence(arm,run):
    r=arm/"runs"
    actor=arm/"policy_impl.py"
    pins={RESULTS/"E-0018/policy.py":OBS_HASH}
    selector={}
    if arm.name=="E-0027":
        manifest=read(r/"Q05/inputs.json")
        for name,h in manifest.items():
            path=ROOT/name
            assert sha(path)==h
            if path.is_relative_to(RESULTS):
                pins[path]=h
        scores={}
        for packet in (6,12):
            folder=r/"Q05"/f"u{packet}"
            score=sum(v["status"]=="SUCCESS" for v in keyed(rows(folder/"dev.jsonl")).values())
            assert score==read(folder/"summary.json")["success"]
            scores[packet]=score
        winner=max(scores,key=scores.get)
        assert read(r/"Q05/selected.json")["packet"]==winner
        weights=r/"Q04T"/f"u{winner}.pt"
        ref=r/"Q05"/f"u{winner}"/"dev.jsonl"
        assert sha(weights)==read(ref.parent/"summary.json")["weights"]
        build=read(arm/"evaluation/native-build.json")
        assert build["rebuilt"]==build["published"]==pins[arm/"rooms.dll"]
        baseline=r/"Q00-r1/dev.jsonl"
        reference=RESULTS/"E-0021/gating/runs/H11-r1/tau-90.jsonl"
        selector={"packet":winner,"dev_scores":scores}
    elif arm.name=="E-0028":
        manifest=read(r/"RG03/manifest.json")
        assert manifest["banks"]["dev"]==DEV_HASH
        for name,h in manifest["sha256"].items():
            pins[ROOT/name]=h
        for name,h in [("policy_impl.py","17c055fad06ba8936a6fdaafc5d10c47cae741a9a90e41c8d4ff1e3ca40c4173"),
                       ("structures.py","f13902f7af5d0b8a5d7a9f8c2489d6449244929be081276e97c16adb4da3c22a")]:
            pins[RESULTS/"E-0021/barriers"/name]=h
        weights=r/"RG03/frozen.pt"
        ref=r/"RG03/dev.jsonl"
        parent=r/"RG02T/head.pt"
        assert sha(parent)==sha(weights)
        selector={"stage":"RG02T","fixed_update":8}
        reference=RESULTS/"E-0020/itinerary/runs/I02/rl-08.jsonl"
        baseline=r/"RG00/dev.jsonl"
    elif arm.name=="E-0029":
        manifest=read(r/"O02-started.json")
        assert manifest["hashes"]["dev"]==DEV_HASH
        for name,h in manifest["code"].items():
            pins[arm/name]=h
        weights=r/"frozen.pt"
        chosen=read(r/"O02-selected.json")
        scores={}
        for step in (4,8,16):
            tag=f"O02-u{step:02}"
            scores[tag]=sum(v["status"]=="SUCCESS" for v in keyed(rows(r/(tag+"-dev.jsonl"))).values())
        winner=max(scores,key=scores.get)
        assert chosen["tag"]==winner and chosen["sha256"]==sha(weights)==sha(r/(winner+".pt"))
        selector={"tag":winner,"dev_scores":scores}
        ref=r/(winner+"-dev.jsonl")
        baseline=r/"O00-dev.jsonl"
        old=RESULTS/"E-0021/conditional/runs"
        reference=old/"G05-u12-dev.jsonl"
        pins[old/"dagger-frozen.pt"]=manifest["hashes"]["g05"]
        pins[reference]=manifest["hashes"]["ref"]
    else:
        raise ValueError(arm)
    b=keyed(rows(baseline))
    h=keyed(rows(reference))
    assert all(v["moves"]==h[n]["moves"] and v["status"]==h[n]["status"] for n,v in b.items())
    assert len(keyed(rows(ref)))==100
    for p in (weights,ref):
        pins[p]=sha(p)
    for p,h in pins.items():
        assert sha(p)==h,(str(p),h,sha(p))
    rel=lambda p:p.relative_to(RESULTS).as_posix()
    return dict(arm=arm.name,run=run,actor=rel(actor),weights=rel(weights),reference=rel(ref),selected=selector,
                inputs={rel(p):h for p,h in pins.items()})

if __name__=="__main__":
    arm=RESULTS/sys.argv[1]
    run=sys.argv[2]
    cards={"E-0027":"E-0027-patch-graph.md","E-0028":"E-0028-ring-routes.md","E-0029":"E-0029-station-identity.md"}
    card=ROOT/"docs/experiments"/cards[arm.name]
    assert re.fullmatch(r"[A-Z]{1,4}[0-9]{2}[a-z]?",run)
    assert re.search(r"(?<![A-Za-z0-9])"+re.escape(run)+r"(?![A-Za-z0-9])",card.read_text(encoding="utf-8"))
    data=evidence(arm,run)
    data.update(registration_sha256=sha(card))
    save(arm/"evaluation/intake.json",data)
    print(run,data["selected"])

