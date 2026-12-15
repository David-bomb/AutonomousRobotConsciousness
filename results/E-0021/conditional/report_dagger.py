"""Проверка полных сохранённых траекторий G04–G05 и сравнение по картам."""
from collections import Counter
import json
import numpy as np
from report import HERE,OUT,lines,obj,sha


OPPOSITE=dict(zip("01234567","23016745"))


def first_reversal(moves):
    streak=1
    for i,(a,b) in enumerate(zip(moves,moves[1:]),1):
        streak=streak+1 if OPPOSITE[a]==b else 1
        if streak==12:
            return i-11
    return None


def main():
    v1=obj("G02-selected.json")
    sup=obj("G04s-selected.json")
    rl=obj("G05-selected.json")
    tags=["G00",v1["tag"],"G04a","G04s-u100","G04s-u200","G05-u04","G05-u08","G05-u12"]
    score={}
    maps={}
    for tag in tags:
        rows=lines(OUT/(tag+"-dev.jsonl"))
        assert len(rows)==len({r["name"] for r in rows})==100
        assert all(r["steps"]==len(r["moves"])==len(r["targets"]) for r in rows)
        if maps:
            assert list(maps["G00"])==[r["name"] for r in rows]
        sequences={}
        for r in rows:
            i=first_reversal(r["moves"])
            if not r["success"] and i is not None:
                sequences[r["name"]]=dict(first=i,targets=r["targets"][i:i+12])
        score[tag]=dict(**obj(tag+"-score.json"),reversal_failures=sequences)
        maps[tag]={r["name"]:r for r in rows}
    pairs={}
    for a,b in [(v1["tag"],"G04a"),("G00","G04a"),("G04a",sup["tag"]),(sup["tag"],rl["tag"]),
                ("G00",rl["tag"]),("G04a",rl["tag"])]:
        gain,loss=[],[]
        for name,old in maps[a].items():
            if maps[b][name]["success"]>old["success"]:
                gain.append(name)
            elif maps[b][name]["success"]<old["success"]:
                loss.append(name)
        pairs[a+" -> "+b]=dict(gain=gain,loss=loss,delta=len(gain)-len(loss))
    data=lines(OUT/"G04d-trips.jsonl")
    train=lines(OUT/"G05-train.jsonl")
    upd=lines(OUT/"G05-updates.jsonl")
    assert len(data)==len({r["name"] for r in data})==320
    used={r["name"] for name in ("G01d-trips.jsonl","G02-train.jsonl") for r in lines(OUT/name)}
    assert not used.intersection(r["name"] for r in data)
    assert all(r["steps"]==len(r["moves"])==len(r["targets"])==len(r["interventions"]) for r in data)
    assert all(set(r["interventions"])<={"0"} for r in data[::2])
    assert len(train)==len({r["name"] for r in train})==120 and len(upd)==12
    assert all(r["steps"]==len(r["moves"])==len(r["rewards"]) for r in train)
    assert all(r["sha_before"]!=r["sha_after"] and r["device"]=="cuda:0" for r in upd)
    assert sha(OUT/"dagger-frozen.pt")==rl["sha256"]
    sample={key:dict(n=len(rows),steps=sum(r["steps"] for r in rows),
                     labels=sum(len(r["queries"]) for r in rows),
                     interventions=sum(r["interventions"].count("1") for r in rows),
                     original_direction_hits=sum(q["original_action"] in q["optimal"]
                                                 for r in rows for q in r["queries"]),
                     status=dict(Counter(r["status"] for r in rows))) for key,rows in
                     [("learner",data[::2]),("mixed",data[1::2])]}
    with np.load(OUT/"G04d-labels.npz") as archive:
        allowed=archive["p"]>-999
        missed=~(allowed & archive["y"]).any(1)
    queries=[(r["name"],r["family"],q) for r in data for q in r["queries"]]
    assert len(queries)==len(missed)
    blocked=[]
    for i in np.flatnonzero(missed):
        name,family,q=queries[i]
        assert q["offset"]==i
        blocked.append(dict(name=name,family=family,**q,allowed=np.flatnonzero(allowed[i]).tolist()))
    (OUT/"G04d-counterexamples.jsonl").write_text("".join(json.dumps(r)+"\n" for r in blocked),encoding="utf-8")
    report=dict(dev=score,pairs=pairs,dagger=sample,valid_queries=obj("G04s-counts.json"),
                no_optimal_action=len(blocked),forced_single_action=sum(len(r["allowed"])==1 for r in blocked),
                unguarded_correct_in_blocked=sum(r["original_action"] in r["optimal"] for r in blocked),
                selected_supervised=sup,selected_rl=rl,train_status=dict(Counter(r["status"] for r in train)),
                train_steps=sum(r["steps"] for r in train),first_update=upd[0],
                min_reward_gradient=min(r["reward_only_head_grad_l2"] for r in upd),
                peak_cuda_bytes=max(r["peak_bytes"] for r in upd),
                runtime_sha256={p.name:sha(p) for p in [*(HERE/"guarded").glob("*.py"),OUT/"dagger-frozen.pt"]},
                raw_sha256={p.name:sha(p) for p in sorted(OUT.glob("G0[45]*.jsonl"))})
    (OUT/"dagger-comparison.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print({t:v["success"] for t,v in score.items()})
    print({key:(len(e["gain"]),len(e["loss"])) for key,e in pairs.items()})


if __name__=="__main__":
    main()
