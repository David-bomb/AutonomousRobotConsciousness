"""Read-only independent arithmetic on the already registered E78 panels and snapshots."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
RUN = EXP / "runs"


def rows(p):
    return [json.loads(row) for row in p.read_bytes().splitlines()]


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def write(name, result):
    with (HERE/name).open("x", encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)


def main():
    pins = read(RUN/"AM-LOCK/inputs.json")["pins"]
    assert all(sha(ROOT/name)==ref for name,ref in pins.items())
    data = rows(ROOT/"results/E-0020/train-t01/train.jsonl")
    orig = read(ROOT/"results/E-0041/runs/Y-SPLIT0/split.json")
    split = read(RUN/"AM-LOCK/split.json")
    for role,size in (("tune",10),("held",20),("fit",80)):
        names = set(orig[role])
        for family, ids in zip(sorted({r["family"] for r in data}),split[role], strict=True):
            ordered = sorted((i for i,r in enumerate(data) if r["family"]==family and r["name"] in names),
                             key=lambda i:sha256(("78001/"+data[i]["name"]).encode()).digest())
            assert ids == ordered[:size]
    all_ids = [i for blocks in split.values() for block in blocks for i in block]
    assert len(set(all_ids)) == len(all_ids) == 1100
    original = rows(ROOT/"results/E-0041/runs/Y05/rl-10.jsonl")
    copied = rows(RUN/"AM00/original.jsonl")
    assert len(original) == len(copied) == 100
    assert all(all(a[k]==b[k] for k in ("name","family","steps","status","success","moves"))
               for a,b in zip(original,copied,strict=True))
    snaps = rows(RUN/"AM01p/snapshots.jsonl") + rows(RUN/"AM01t/snapshots.jsonl")
    witnesses = rows(RUN/"AM01p/episodes.jsonl") + rows(RUN/"AM01t/episodes.jsonl")
    assert len({r["name"] for r in witnesses})==len(witnesses)==300
    for role in ("tune", "held"):
        assert {r["name"] for r in snaps if r["group"]==role} == {data[i]["name"] for b in split[role] for i in b}
    assert all(r["status"]=="SUCCESS" and r["steps"]==len(r["moves"]) for r in witnesses)
    expected_ticks = {(r["name"], k*r["steps"]//4) for r in witnesses for k in range(4)}
    assert len(snaps)==len(expected_ticks) and {(r["name"],r["step"]) for r in snaps}==expected_ticks

    def posterior(scores,t):
        ex = [math.exp((s-max(scores))/t) for s in scores]
        return [v/sum(ex) for v in ex]
    tune = [r for r in snaps if r["group"]=="tune"]
    nll = {t:sum(-math.log(posterior(r["scores"],t)[r["label"]]) for r in tune)/len(tune) for t in (.7,1.,1.5,2.)}
    T = min(nll,key=lambda t:(nll[t],abs(t-1),t))
    registered = read(RUN/"AM01t/result.json")
    assert T==registered["temperature"]
    counts = Counter()
    cells = defaultdict(Counter)
    loss = {m:[] for m in ("SUM","MAX")}
    for r in snaps:
        if r["group"]!="held":
            continue
        p = posterior(r["scores"],T)
        cmd,target,truth = r["commands"],r["label"],set(r["true_moves"])
        sums = [sum(v for c,v in zip(cmd,p) if c==a) for a in range(8)]
        maxima = [max((v for c,v in zip(cmd,p) if c==a),default=0.) for a in range(8)]
        map_slot = max(range(len(p)),key=p.__getitem__)
        hit = map_slot == target
        counts.update(states=1, map_address_correct=hit, true_address_proposal_correct=cmd[target] in truth,
                      map_correct_and_proposal_correct=hit and cmd[target] in truth,
                      multiple_optimal=len(truth)>1, support_misses_truth=not bool(set(cmd)&truth))
        votes = []
        for mode, mass in (("SUM",sums),("MAX",maxima)):
            vote = max(range(8),key=mass.__getitem__)
            good = vote in truth
            votes.append(good)
            counts[mode+"_correct"] += good
            cells[r["name"]][mode] += good
            event = sum(mass[a] for a in truth)/sum(mass)
            if event:
                loss[mode].append(-math.log(event))
        counts["SUM_only"] += votes==[True,False]
        counts["MAX_only"] += votes==[False,True]
    assert counts["SUM_correct"]==registered["counts"]["SUM_correct"]
    assert counts["MAX_correct"]==registered["counts"]["MAX_correct"]
    full = {m:{"positive_states":len(v), "mean_finite":sum(v)/len(v), "infinite_states":counts["states"]-len(v)}
            for m,v in loss.items()}
    write("AM01-audit.json",dict(pin_count=len(pins), split_sha=sha(RUN/"AM-LOCK/split.json"),
          reference_commands=sum(r["steps"] for r in copied), reference_score=sum(r["success"] for r in copied),
          witnesses=300, temperature=T, tune_nll=nll, counts=counts, event_nll=full,
          by_map=cells, map_signs=Counter((c["SUM"]>c["MAX"])-(c["SUM"]<c["MAX"]) for c in cells.values())))


if __name__=="__main__":
    main()
