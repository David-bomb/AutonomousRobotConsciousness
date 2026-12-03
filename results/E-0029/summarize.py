"""Поимённая сверка зарегистрированных результатов без новых поездок."""
from collections import Counter
import hashlib
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent
OUT=HERE/"runs"


def lines(name):
    return [json.loads(s) for s in (OUT/name).read_text(encoding="utf-8").splitlines()]


def obj(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_reversal(s):
    opposite=dict(zip("01234567","23016745"))
    size=1
    for i,(a,b) in enumerate(zip(s,s[1:]),1):
        size=size+1 if opposite[a]==b else 1
        if size==12:
            return i-11
    return None


def main():
    sup=obj("O01s-selected.json")
    rl=obj("O02-selected.json")
    tags=["O00","O01s-e4-g5","O01s-e4-g10","O01s-e8-g5","O01s-e8-g10",
          "O02-u04","O02-u08","O02-u16","O03t","O03p"]
    cases={}
    scores={}
    dev_path=HERE.parents[0]/"E-0018/data/dev.jsonl"
    assert digest(dev_path)=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    dev={r["name"]:(sum(row.count("F") for row in r["grid"]),sum(row.count("R") for row in r["grid"]))
         for r in map(json.loads,dev_path.read_text(encoding="utf-8").splitlines())}
    for tag in tags:
        rows=lines(tag+"-dev.jsonl")
        indexed={r["name"]:r for r in rows}
        assert len(rows)==len(indexed)==100 and set(indexed)==set(dev)
        assert all(r["steps"]==len(r["moves"])==len(r["points"])==len(r["counterfactual"]) for r in rows)
        for r in rows:
            assert r["success"]==int(r["status"]=="SUCCESS")
            for a,t,d in zip(r["moves"],r["points"],r["counterfactual"]):
                slot={"O03t":1,"O03p":0}.get(tag,2)
                assert d[slot]==t and d[slot+5]==int(a)
        cases[tag]=indexed
        scores[tag]=dict(**obj(tag+"-score.json"),reversal_failures=sum(
            not r["success"] and first_reversal(r["moves"]) is not None for r in rows))
    pairs={}
    for a,b in [("O00",sup["tag"]),(sup["tag"],rl["tag"]),("O00",rl["tag"]),
                ("O03p","O03t"),("O03t",rl["tag"]),("O03p",rl["tag"])]:
        out={}
        for group,names in [("all",list(dev)),("at_least_two_stations_of_a_kind",[n for n,(f,r) in dev.items() if max(f,r)>=2]),
                 ("at_most_one_per_kind",[n for n,(f,r) in dev.items() if max(f,r)<=1])]:
            gain=[n for n in names if cases[b][n]["success"]>cases[a][n]["success"]]
            loss=[n for n in names if cases[b][n]["success"]<cases[a][n]["success"]]
            out[group]=dict(n=len(names),old=sum(cases[a][n]["success"] for n in names),
                new=sum(cases[b][n]["success"] for n in names),gain=gain,loss=loss,delta=len(gain)-len(loss),
                identical_commands=sum(cases[a][n]["moves"]==cases[b][n]["moves"] for n in names))
        pairs[a+" -> "+b]=out
    train=lines("O02-train.jsonl")
    meta=lines("O01d-trips.jsonl")
    updates=lines("O02-updates.jsonl")
    assert len(meta)==len({r["name"] for r in meta})==1000
    assert len(train)==len({r["name"] for r in train})==192 and len(updates)==16
    assert all(r["steps"]==len(r["moves"])==len(r["rewards"])==len(r["points"]) for r in train)
    held={r["name"] for r in meta if r["split"]=="diagnostic"}
    assert not held.intersection(r["name"] for r in train)
    assert all(r["sha_before"]!=r["sha_after"] and r["device"]=="cuda:0" for r in updates)
    assert rl["sha256"]==digest(OUT/"frozen.pt")==digest(OUT/(rl["tag"]+".pt"))
    d=lines("direction-diagnostics.jsonl")
    for r in d:
        for key in ("all","multi"):
            n=r["n" if key=="all" else "multi"]
            r[key+"_mean_regret"]=r[key+"_regret"]/max(1,n)
            r[key+"_accuracy"]=r[key+"_hit"]/max(1,n)
        r["nearest_multi_accuracy"]=r["nearest_multi_hit"]/max(1,r["nearest_multi"])
    result=dict(scores=scores,pairs=pairs,supervised=sup,rl=rl,diagnostics=d,
                source_status=dict(Counter(r["status"] for r in meta)),splits=dict(Counter(r["split"] for r in meta)),
                observations=dict(Counter(r["split"] for r in lines("O01d-index.jsonl"))),
                native_train_status=dict(Counter(r["status"] for r in train)),native_train_steps=sum(r["steps"] for r in train),
                first_gpu_update=updates[0],peak_bytes=max(r["peak_bytes"] for r in updates),
                runtime_sha256={p.name:digest(p) for p in (HERE/"policy_impl.py",HERE/"route_base.py",
                                                           HERE/"direction_base.py",OUT/"frozen.pt")},
                journal_sha256={p.name:digest(p) for p in sorted(OUT.glob("*.jsonl"))})
    (OUT/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print({t:v["success"] for t,v in scores.items()})
    print({k:(len(v["all"]["gain"]),len(v["all"]["loss"])) for k,v in pairs.items()})


if __name__=="__main__":
    main()
