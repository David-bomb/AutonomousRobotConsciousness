"""Проверка первичных данных O-v2 и покартное сравнение без заездов."""
from collections import Counter
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUT = HERE/"runs"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(name):
    return list(map(json.loads, (OUT/name).read_text(encoding="utf-8").splitlines()))


def obj(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))


def main():
    sup, rl = (obj(n+"-selected.json") for n in ("O05s","O06"))
    assert sha(OUT/"outcome-frozen.pt") == sha(OUT/(rl["tag"]+".pt")) == rl["sha256"]
    assert sha(OUT/"outcome-sup.pt") == sha(OUT/(sup["tag"]+".pt")) == sup["sha256"]
    factual = lines("O04d-train.jsonl")
    idx = {r["name"]:r for r in factual}
    assert len(factual) == len(idx) == 480
    diag = {r["name"] for r in lines("O01d-trips.jsonl") if r["split"]=="diagnostic"}
    assert not diag.intersection(idx)
    labels, arm_status, cases = Counter(), Counter(), {}
    for r in factual:
        assert len(r["moves"]) == r["steps"]
        prev = -5
        for p in r["forks"]:
            i = p["step"]
            alt, orig = p["alternative"], p["original"]
            branch = p["branch"]
            assert (i-prev >= 5 and p["clone_verified"] and branch["moves"][:i] == r["moves"][:i]
                    and int(branch["moves"][i]) == alt[1] and int(r["moves"][i]) == orig[1]
                    and orig[0] != alt[0] and orig[1] != alt[1]
                    and p["delta"] == branch["success"]-r["success"]
                    and len(branch["moves"]) == branch["steps"])
            prev = i
            labels[p["delta"]] += 1
            arm_status[branch["status"]] += 1
            if p["delta"] not in cases:
                cases[p["delta"]] = dict(name=r["name"], family=r["family"], step=i, position=p["position"],
                      original=orig, alternative=alt, factual_status=r["status"], suffix_status=branch["status"])
    train = lines("O06-train.jsonl")
    assert len(train) == len({r["name"] for r in train}) == 192
    assert all(r["name"] in idx and r["baseline_return"] == .25+.5*idx[r["name"]]["success"]
               and len(r["moves"]) == r["steps"] for r in train)
    stages = ("O04b","O05s-t0","O05s-t12","O06-u04","O06-u08","O06-u16","O07p")
    runs, scores = {}, {}
    for t in stages:
        rows = lines(t+"-dev.jsonl")
        lookup = {r["name"]:r for r in rows}
        assert len(rows) == len(lookup) == 100
        for r in rows:
            assert r["steps"] == len(r["moves"]) and r["success"] == int(r["status"]=="SUCCESS")
            for i,t0,a0,t1,a1,sw,_ in r["disputes"]:
                assert t0!=t1 and a0!=a1 and int(r["moves"][i]) == (a1 if sw else a0)
        runs[t] = lookup
        scores[t] = dict(**obj(t+"-score.json"), maps_switched=sum(any(q[5] for q in r["disputes"]) for r in rows),
                          maps_disputed=sum(bool(r["disputes"]) for r in rows))
    pairs = {}
    for before, after in (("O04b",sup["tag"]),(sup["tag"],rl["tag"]),("O07p",rl["tag"]),("O04b","O07p")):
        old, new = runs[before],runs[after]
        assert set(old)==set(new)
        plus,minus, switches = [],[],[]
        for name in old:
            x,y = old[name],new[name]
            i = next((i for i,(a,b) in enumerate(zip(x["moves"],y["moves"])) if a!=b),None)
            if i is None:
                assert x["moves"]==y["moves"] and x["status"]==y["status"]
                continue
            if x["success"]!=y["success"]:
                (plus if y["success"] else minus).append(name)
                state = next((d for d in y["disputes"] if d[0]==i),None)
                assert state is not None
                switches.append(dict(name=name,family=y["family"],step=i,from_status=x["status"],to_status=y["status"],
                    from_action=int(x["moves"][i]),to_action=int(y["moves"][i]),first_dispute=state))
        pairs[before+" -> "+after] = dict(gain=plus,loss=minus,first_divergence=switches,
            equal_traces=sum(old[n]["moves"]==new[n]["moves"] for n in old))
    updates = lines("O06-updates.jsonl")
    nonzero = [u for u in updates if u["norm"]>0]
    assert nonzero and all(u["device"]=="cuda:0" and u["sha_before"]!=u["sha_after"] for u in nonzero)
    sources = [*sorted((HERE/"outcome").glob("*.py")),OUT/"outcome-frozen.pt"]
    result = dict(scores=scores,pairs=pairs,supervised=sup,rl=rl,labels=dict(labels),
        label_collection=obj("O04d-counts.json"),branched_status=dict(arm_status),train_examples=cases,
        rl_train_status=dict(Counter(r["status"] for r in train)),rl_train_steps=sum(r["steps"] for r in train),
        rl_decisions=sum(len(r["disputes"]) for r in train),first_cuda=nonzero[0],
        peak_bytes=max(u["peak_bytes"] for u in nonzero),runtime_sha256={p.name:sha(p) for p in sources},
        journals={p.name:sha(p) for p in OUT.glob("O0[4-7]*jsonl")})
    (OUT/"outcome-comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print({t:v["success"] for t,v in scores.items()})
    print({k:(len(v["gain"]),len(v["loss"])) for k,v in pairs.items()})


if __name__=="__main__":
    main()
