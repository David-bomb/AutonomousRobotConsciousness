"""Reconcile complete registered dev tapes, retaining first command differences by map."""
from collections import Counter
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent/"runs"


def load(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(rows)==len({r["name"] for r in rows})==100
    return {r["name"]:r for r in rows}


def paired(left,right):
    assert left.keys()==right.keys()
    counts = {}
    rows = []
    for name,r in left.items():
        s = right[name]
        assert r["family"] == s["family"]
        first = next((i for i,(a,b) in enumerate(zip(r["moves"],s["moves"])) if a!=b),None)
        if first is None:
            assert r["moves"]==s["moves"] and r["status"]==s["status"]
        e1 = next((e for e in r["events"] if e["t"]==first),None)
        e2 = next((e for e in s["events"] if e["t"]==first),None)
        rows.append(dict(name=name,family=r["family"],left=r["status"],right=s["status"],first_difference=first,
                         left_action=r["moves"][first] if first is not None else None,
                         right_action=s["moves"][first] if first is not None else None,
                         first_motifs=[e["kind"] if e else None for e in (e1,e2)]))
        group = counts.setdefault(r["family"],Counter())
        group.update(maps=1,left=r["success"],right=s["success"],different=int(first is not None),
                     gained=int(r["success"]>s["success"]),lost=int(r["success"]<s["success"]))
    return dict(by_family=counts,overall=sum(counts.values(),Counter()),rows=rows)


def exposure(records):
    groups = {}
    for r in records.values():
        out = groups.setdefault(r["family"],Counter())
        ev = r["events"]
        out.update(maps=1,steps=r["steps"],active_maps=int(bool(ev)),active_steps=len(ev),
                   changed_maps=int(r["changed"]>0),changed_steps=r["changed"],
                   off_family_maps=int(any(e["kind"]!=r["family"] for e in ev)),
                   off_family_steps=sum(e["kind"]!=r["family"] for e in ev),
                   predicted=sum(e["predicted"] for e in ev),wrong=sum(e["predicted"]-e["correct"] for e in ev),
                   rim_predicted=sum(e["frame_predicted"] for e in ev),
                   rim_wrong=sum(e["frame_predicted"]-e["frame_correct"] for e in ev))
    return groups


def main():
    g05 = load(RUN/"GR00/g05.jsonl")
    structured = load(RUN/"GR01/structured.jsonl")
    permuted = load(RUN/"GR01/independent.jsonl")
    out = dict(structured_vs_permuted=paired(structured,permuted),structured_vs_g05=paired(structured,g05),
               permuted_vs_g05=paired(permuted,g05),structured_exposure=exposure(structured),
               permuted_exposure=exposure(permuted))
    with (RUN/"GR01/comparisons.json").open("x", encoding="utf-8") as f:
        json.dump(out,f,indent=2)


if __name__=="__main__":
    main()
