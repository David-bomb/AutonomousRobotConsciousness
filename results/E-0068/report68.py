"""Descriptive reconstruction statistics for the fixed, separately assigned T01 maps."""
from collections import Counter
import statistics
import numpy as np
from common68 import DEV,G,HERE,ROOT,RUN,read,rows,save,sha


def scoregroup(allrows):
    ok=[e for e in allrows if e["reason"]=="ok"];n=len(allrows)
    def mean(z):return float(np.mean(z)) if len(z) else None
    data=dict(n=n,accepted=len(ok),rate=len(ok)/n if n else None,reasons=dict(Counter(e["reason"] for e in allrows)),
        reset=sum(e["reset"] for e in ok),both_service_possible=sum(set(e["broad"])>={1,2} for e in ok),
        actual_starts_in_set=sum(e["inside_start"] for e in ok),actual_type_in_set=sum(e["inside_type"] for e in ok),
        mean_start_set=mean([e["starts"] for e in ok]),mean_last_set=mean([len(e["broad"]) for e in ok]),
        cover_start_correct=sum(e["true_start"]==e["start_top"] for e in ok),
        distance_start_correct=sum(e["true_start"]==e["distance_top"] for e in ok))
    for arm in ("order","unordered"):
        correct=sum(np.argmax(e[arm]["p"])==e["true_kind"] for e in ok)
        brier=[sum((p-float(i==e["true_kind"]))**2 for i,p in enumerate(e[arm]["p"])) for e in ok]
        mae=[abs(e["true_age"]-e[arm]["age"]) for e in ok if e["true_age"] is not None and e[arm]["age"] is not None]
        data[arm]=dict(correct=int(correct),conditional_accuracy=correct/len(ok) if ok else None,
            unconditional_accuracy=correct/n if n else None,brier=mean(brier),mae=mean(mae),age_pairs=len(mae))
    return data


def diagnostics(records):
    labels=[e for r in records for e in r["labels"]]
    changed=[e for e in labels if e["reason"]=="ok" and not np.allclose(e["order"]["p"],e["unordered"]["p"],rtol=0,atol=1e-10)]
    deltas=[]
    for r in records:
        eligible=[e for e in r["labels"] if len(e.get("broad",[]))>1]
        if eligible:
            a=scoregroup(eligible);deltas.append(dict(name=r["name"],n=len(eligible),difference=a["unordered"]["brier"]-a["order"]["brier"]))
    return dict(maps=len(records),all=scoregroup(labels),ambiguity=scoregroup([e for e in labels if len(e.get("broad",[]))>1]),
        differing_probabilities=scoregroup(changed),ambiguous_map_differences=deltas,
        nonreset=scoregroup([e for e in labels if not e.get("reset",False)]),
        by_family={f:scoregroup([e for r in records if r["family"]==f for e in r["labels"]]) for f in sorted({r["family"] for r in records})},
        by_true_type={str(k):scoregroup([e for e in labels if e["true_kind"]==k]) for k in range(3)})


def manifest():
    frozen=RUN/"H-RT/frozen.pt";traces=RUN/"H-F/ppo.jsonl"
    files=[frozen,traces,DEV,HERE/"policy_impl.py",HERE/"history68.py",HERE/"replay_dev.py",ROOT/"results/E-0018/policy.py",
        ROOT/"results/E-0042/policy_impl.py",ROOT/"results/E-0032/policy_impl.py",G/"runs/dagger-frozen.pt",
        *[G/"guarded"/n for n in ("policy_impl.py","route_base.py","direction_base.py")],
        *[ROOT/"maze"/(n+".py") for n in ("grid","levels","environment","memory","interface")]]
    return dict(weights=frozen.relative_to(HERE).as_posix(),dev_reference=traces.relative_to(HERE).as_posix(),
        code_and_data={f.relative_to(ROOT).as_posix():sha(f) for f in files},score=read(RUN/"H-F/result.json")["ppo"]["score"])


if __name__=="__main__":
    out=RUN/"H-S";out.mkdir(exist_ok=False)
    save(out/"diagnostics.json",diagnostics(rows(RUN/"H-X/maps.jsonl")))
    train=rows(RUN/"H-P1/maps.jsonl")+rows(RUN/"H-A/maps.jsonl");save(out/"train.json",diagnostics(train))
    results={tag:read(RUN/tag/"result.json") for tag in "H00 H-M H-P1 H-A H-X H-IP H-IT H-D H-RP H-RT H-F".split()}
    save(out/"phase-results.json",results);save(HERE/"handoff-manifest.json",manifest())
