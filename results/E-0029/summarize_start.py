"""Сверка разбиений, полного парного исхода и единственной стартовой команды."""
from collections import Counter
import hashlib
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent
OUT=HERE/"runs"


def rows(name):
    return list(map(json.loads,(OUT/name).read_text(encoding="utf-8").splitlines()))


def obj(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def full(r):
    assert len(r["moves"])==r["steps"] and r["success"]==int(r["status"]=="SUCCESS")


def main():
    dataset=rows("O08d-train.jsonl")
    split=obj("O08d-split.json")
    assert sha(OUT/"O08d-split.json")==obj("O08d-split-sha.json")["sha256"]
    assert sha(OUT/"O08d-train.jsonl")==obj("O08d-counts.json")["data_sha"]
    assert len({r["name"] for r in dataset})==2100 and len(set.union(*(set(v) for v in split.values())))==2484
    labels={}
    journal=rows("O01d-trips.jsonl")
    replay={r["name"] for r in journal}
    diag={r["name"] for r in journal if r["split"]=="diagnostic"}
    rl2={r["name"] for r in rows("O02-train.jsonl")}
    rl6={r["name"] for r in rows("O06-train.jsonl")}
    overlaps={}
    for group,names in split.items():
        names=set(names)
        assert not names&diag
        overlaps[group]=dict(n=len(names),prior_J01t=len(names&replay),prior_O02=len(names&rl2),prior_O06=len(names&rl6))
        if group!="fit":
            assert not names&(rl2|rl6)
    for group in ("fit","cal"):
        part=[r for r in dataset if r["split"]==group]
        assert [r["name"] for r in part]==split[group]
        diff=Counter()
        for r in part:
            f,b=r["factual"],r["branch"]
            full(f)
            assert int(f["moves"][0])==r["original"][1]
            if b is None:
                assert r["x"] is None and r["alternative"] is None
                continue
            full(b)
            assert (r["original"][0]!=r["alternative"][0] and int(b["moves"][0])==r["alternative"][1]
                    and f["moves"][0]!=b["moves"][0] and len(r["x"])==192)
            diff[b["success"]-f["success"]]+=1
        labels[group]=dict(disputes=sum(diff.values()),labels=dict(diff),
                           base=sum(r["factual"]["success"] for r in part),n=len(part))
    runs={t:{r["name"]:r for r in rows(t+"-dev.jsonl")} for t in
          ("O08b","O09s","O10-u04","O10-u08","O10-u12","O11p")}
    scores={t:obj(t+"-score.json") for t in runs}
    sel=obj("O10-selected.json")
    assert sha(OUT/"start-frozen.pt")==sel["sha256"]==sha(OUT/(sel["tag"]+".pt"))
    pairs={}
    for t,run in runs.items():
        assert len(run)==100
        for r in run.values():
            full(r)
            a=r["alternative"] if r["switched"] else r["original"]
            assert a[1]==int(r["moves"][0])
    for b,a in (("O08b","O09s"),("O09s",sel["tag"]),("O11p",sel["tag"]),("O08b","O11p")):
        before,after=runs[b],runs[a]
        comparable={"gain":[],"loss":[],"equal_commands":0,"changed_first":0,"examples":[]}
        for name,x in before.items():
            y=after[name]
            assert x["original"]==y["original"] and x["alternative"]==y["alternative"]
            if x["moves"][0]==y["moves"][0]:
                assert x["moves"]==y["moves"] and x["status"]==y["status"]
                comparable["equal_commands"]+=1
            else:
                comparable["changed_first"]+=1
            delta=y["success"]-x["success"]
            if delta:
                comparable["gain" if delta>0 else "loss"].append(name)
                comparable["examples"].append(dict(name=name,family=y["family"],default=y["original"],alternative=y["alternative"],
                         from_status=x["status"],to_status=y["status"],switch_from=x["switched"],switch_to=y["switched"]))
        pairs[b+" -> "+a]=comparable
    train=rows("O10-train.jsonl")
    assert [r["name"] for r in train]==split["rl"]
    for r in train:
        full(r)
        full(r["control"])
        if r["switched"]:
            assert r["moves"][0]!=r["control"]["moves"][0]
        else:
            assert r["moves"]==r["control"]["moves"]
    updates=rows("O10-updates.jsonl")
    assert len(updates)==12
    changed=[u for u in updates if u["norm"]>0]
    assert all(u["device"]=="cuda:0" and (u["weight_l2"]>0)==(u["norm"]>0)==(u["sha_before"]!=u["sha_after"]) for u in updates)
    result=dict(scores=scores,pairs=pairs,labels=labels,overlaps=overlaps,supervised=obj("O09s-selected.json"),rl=sel,
       supervised_calibration=rows("O09s-cal.jsonl"),first_nonzero_cuda=(changed or [None])[0],
       changed_updates=len(changed),peak_bytes=max(u["peak_bytes"] for u in updates),
       train_status=dict(Counter(r["status"] for r in train)),train_steps=sum(r["steps"] for r in train),
       train_changes=dict(Counter(r["success"]-r["control"]["success"] for r in train)),
       jsha={p.name:sha(p) for p in (list(OUT.glob("O08*.jsonl"))+list(OUT.glob("O09*.jsonl"))+
                                    list(OUT.glob("O10*.jsonl"))+list(OUT.glob("O11*.jsonl")))})
    (OUT/"start-comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print({t:v["success"] for t,v in scores.items()},{k:(len(v["gain"]),len(v["loss"])) for k,v in pairs.items()})


if __name__=="__main__":
    main()
