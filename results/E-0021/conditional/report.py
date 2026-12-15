"""Проверка журналов и парные сравнения без симулятора."""
from collections import Counter
import hashlib
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent
OUT=HERE/"runs"


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def obj(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    sup=obj("G01s-selected.json")
    rl=obj("G02-selected.json")
    tags=["G00","G01s-e06-g05","G01s-e06-g10","G01s-e12-g05","G01s-e12-g10",
          "G02-u04","G02-u08","G02-u16","G03"]
    maps={}
    for tag in tags:
        rows=lines(OUT/(tag+"-dev.jsonl"))
        indexed={r["name"]:r for r in rows}
        assert len(rows)==len(indexed)==100
        assert all(r["steps"]==len(r["moves"])==len(r["targets"]) for r in rows)
        if maps:
            assert list(maps["G00"])==list(indexed)
        maps[tag]=indexed
    transitions={}
    for a,b in [("G00",sup["tag"]),(sup["tag"],rl["tag"]),("G00",rl["tag"]),("G03",rl["tag"])]:
        gain,loss=[],[]
        for name,old in maps[a].items():
            new=maps[b][name]
            if new["success"]>old["success"]:
                gain.append(name)
            elif new["success"]<old["success"]:
                loss.append(name)
        transitions[a+" -> "+b]=dict(gain=gain,loss=loss,delta=len(gain)-len(loss))
    matches=obj("G00-match.json")
    assert matches["matched"]==100
    samples=lines(OUT/"G01d-shards.jsonl")
    replay=lines(OUT/"G01d-trips.jsonl")
    updates=lines(OUT/"G02-updates.jsonl")
    train=lines(OUT/"G02-train.jsonl")
    assert len(samples)==50 and len(replay)==len({r["name"] for r in replay})==1000
    assert len(train)==len({r["name"] for r in train})==160 and len(updates)==16
    assert all(r["steps"]==len(r["moves"])==len(r["rewards"]) for r in train)
    assert all(r["sha_before"]!=r["sha_after"] and r["device"]=="cuda:0" for r in updates)
    assert sha(OUT/"frozen.pt")==rl["sha256"]
    stats=dict(scores={t:obj(t+"-score.json") for t in tags},supervised=sup,rl=rl,pairs=transitions,
               direction=lines(OUT/"G01s-direction.jsonl"),g00_match=matches,
               labels={split:{"states":sum(s["snapshots"] for s in samples if s["holdout"]==hold),
                                "queries":sum(s["pairs"] for s in samples if s["holdout"]==hold)}
                       for split,hold in [("fit",False),("heldout_train",True)]},
               native_train_status=dict(Counter(r["status"] for r in train)),
               j01t_status=dict(Counter(r["status"] for r in replay)),
               native_train_steps=sum(r["steps"] for r in train),
               first_update=updates[0],max_cuda_bytes=max(r["peak_bytes"] for r in updates),
               min_reward_grad=min(r["reward_only_head_grad_l2"] for r in updates),
               runtime_sha256={p.name:sha(p) for p in (HERE/"route_base.py",HERE/"policy_impl.py",OUT/"frozen.pt")},
               trace_sha256={p.name:sha(p) for p in sorted(OUT.glob("*.jsonl"))})
    (OUT/"comparison.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf-8")
    print({t:v["success"] for t,v in stats["scores"].items()})
    print({k:(len(v["gain"]),len(v["loss"])) for k,v in transitions.items()})


if __name__=="__main__":
    main()
