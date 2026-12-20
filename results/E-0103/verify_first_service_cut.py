"""Воспроизводимая проверка опубликованных online-снимков до первого бюджета сервисных пар."""
from collections import Counter
import json
from review_revision import check_inventory
from pathlib import Path
from unittest.mock import patch

from protocol import HERE,course,digest,read
import verify_series as verifier

OUT=HERE/"through-first-service"
TAG="through-first-service-frozen"


def capture():
    cutoff=read(HERE/"service-goal-holdout/first-budget.json")["points"]["service-reached-safe"]
    stop=cutoff["folder"]
    files={}
    with (HERE/"events.jsonl").open(encoding="utf-8") as events:
        for line in events:
            e=json.loads(line)
            if e["event"]!="measured": continue
            folder=e["folder"]
            f=HERE/folder/"summary.json"
            assert read(f)["weights"]==e["weights"]
            files[folder]=digest(f)
            if folder==stop:
                assert e["weights"]==cutoff["weights"]
                break
        else: raise ValueError("Closing native service snapshot missing")
    check_inventory(OUT/"inventory.json",dict(code=digest(Path(__file__)),verifier=digest(HERE/"verify_series.py"),
                    cutoff=stop,weights=cutoff["weights"],folders=files))


def main():
    capture()
    inventory=read(OUT/"inventory.json")
    files=[HERE/f/"summary.json" for f in sorted(inventory["folders"])]
    for f in files:
        assert digest(f)==inventory["folders"][f.parent.relative_to(HERE).as_posix()]
    original=Path.glob
    run_root=HERE/"runs"
    def sealed(path,pattern,*args,**kwargs):
        if path==run_root and pattern=="*/*/summary.json": return iter(files)
        return original(path,pattern,*args,**kwargs)
    # Restrict only the snapshot enumeration. Primary training tapes, physical constants,
    # split plans, native goals, metrics and all checks are handled by the ordinary auditor.
    with patch.object(Path,"glob",sealed):
        verifier.verify(TAG)
    report=read(HERE/(TAG+"-verification.json"))
    assert {f"runs/{p['branch']}/{p['budget']}" for p in report["results"]}==inventory["folders"].keys()
    tail=verifier.interruption_tail()
    totals=Counter(report["unique_training_cost"])
    totals.update({k:tail[k] for k in ("commands","rides","updates")})
    course.register(OUT/"receipt.json",dict(inventory=digest(OUT/"inventory.json"),audit=digest(HERE/(TAG+"-verification.json")),
                    snapshots=report["snapshots"],branches=report["branches"],dev=report["confirmed_by_tapes"],
                    interruption=tail,physical_including_interruption=totals,dev_episodes=report["dev_episodes"],
                    stage_episodes=report["stage_episodes"],scope="Online physical learning only; auxiliary data collection and preparation are registered separately."))
    print("Fixed roster verified",dict(totals),flush=True)


if __name__=="__main__":
    main()
