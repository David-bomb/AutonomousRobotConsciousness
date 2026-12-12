"""Проверить реальные обязательные объезды на dev по всем выпущенным онлайн-снимкам до заданной границы."""
from collections import Counter
from pathlib import Path
import json

from protocol import DEV, HERE, course, digest, read
from service_avoidance_audit import OUT as MAPS, run_case

OUT = HERE/"series-service-coverage"
LAST = "runs/grpo-g4-achieved34-service-goals-s95002-service-reached-safe/131072"


def main():
    seen = {}
    with (HERE/"events.jsonl").open(encoding="utf-8") as file:
        for line in file:
            event = json.loads(line)
            if event["event"]!="measured":
                continue
            k = event["folder"]
            s = HERE/k/"summary.json"
            assert read(s)["weights"]==event["weights"]
            seen[k] = digest(s)
            if k==LAST:
                break
        else:
            raise RuntimeError("Missing sealed comparison endpoint")
    spec = dict(code=digest(Path(__file__)), split=digest(DEV), labels=digest(MAPS/"result.json"), cutoff=LAST,
                snapshots=seen, design="Count actual wins on the eight original dev maps on which no geometric shortest "
                "path is physically feasible, in every previously frozen online policy through the stated endpoint. "
                "Reconstruct every distinct successful command tape on these maps using the ordinary native physics. "
                "Check whether a station the agent actually visited lay outside all geometric shortest paths. "
                "No new action choice, policy, resources, evaluation rollout or training data. "
                "Report separately the best individual policy, aggregate coverage and ties.")
    course.register(OUT/"registration.json",spec)
    labels = read(MAPS/"result.json")["maps"]["dev"]
    hard = {n for n,l in labels.items() if l["classification"]=="no_safe_geodesic"}
    assert len(labels)==100 and len(hard)==8
    layouts = {r["name"]:course.enriched(r) for r in course.assess_rows("dev") if r["name"] in hard}
    checks, points, freq = {}, {}, Counter()
    ever = set()
    for k in seen:
        folder = HERE/k
        summary = read(folder/"summary.json")
        rs = read(folder/"dev/rides.json")
        assert {r["name"] for r in rs}==set(labels) and sum(r["success"] for r in rs)==summary["dev"]
        won = []
        outside = []
        for r in rs:
            n = r["name"]
            if n not in hard or not r["success"]:
                continue
            case = n+"/"+r["commands"]
            if case not in checks:
                evidence = run_case(layouts[n],r)
                assert evidence["won"] and not evidence["can_avoid"] and evidence["used"] and evidence["classification"]=="no_safe_geodesic"
                checks[case] = evidence
            won.append(n)
            if checks[case]["off_station"]:
                outside.append(n)
        freq[len(won)] += 1
        ever.update(won)
        points[k] = dict(weights=summary["weights"],dev=summary["dev"],hard=sorted(won),
                         off_station=sorted(outside),tape=digest(folder/"dev/rides.json"))
    peak = max(freq)
    candidates = [k for k,r in points.items() if len(r["hard"])==peak]
    best = max(candidates,key=lambda k:points[k]["dev"])
    result = dict(registration=digest(OUT/"registration.json"),snapshots=len(points),hard=sorted(hard),
                  histogram=freq, ever=sorted(ever), unique_winning_trajectories=len(checks),
                  unique_with_off_station=sum(r["off_station"] for r in checks.values()),peak_single=peak,
                  best_total_among_peak=best,points=points,checks=checks)
    course.register(OUT/"result.json",result)
    print("Physical mandatory service detours",len(points),dict(freq),"ever",len(ever),"of",len(hard),
          "unique rides",len(checks),"peak",peak,"best",best,points[best]["dev"],flush=True)


if __name__=="__main__":
    main()
