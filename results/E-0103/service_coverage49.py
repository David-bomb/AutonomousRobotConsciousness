"""Покрытие dev замороженными сетями. Никаких запусков симулятора или подгонки по картам."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
from service_dev_cohort import OUT, ROOT, checked, require, sha

LEADER = "runs/grpo-g4-turntune48-eachnativefull-16-s95002-elite-transfer/1024"
LOW = 36


def summary(points):
    sets = {p["won"] for p in points}
    return dict(count=len(points), branches=len({p["point"].rsplit("/",1)[0] for p in points}),
        weights=len({p["weights"] for p in points}), distinct=len(sets),
        extra=Counter(str(p["additional"]) for p in points),
        union=len(frozenset.union(*sets)), shared=len(frozenset.intersection(*sets)))


def scan(end):
    src = (OUT / f"audit/through-{end}.json").read_bytes()
    phases = json.loads(src)["phases"]
    require(set(map(int, phases)) == set(range(80, end + 1)), "cohort")
    points = []
    names = None
    cache = {}
    seen = set()
    for i in range(80, end+1):
        audit = checked(OUT / f"audit/phase-{i}.json", phases[str(i)])
        require(audit["phase"] == i, i)
        for folder, rec in audit["points"].items():
            if rec["dev"] < LOW:
                continue
            require(folder not in seen and not Path(folder).is_absolute() and ".." not in folder, folder)
            seen.add(folder)
            digest = rec["tapes"]["dev"]
            path = ROOT / folder / "dev/rides.json"
            if digest not in cache:
                rides = checked(path, digest)
                keys = {x["name"] for x in rides}
                require(len(keys) == len(rides) == 100, folder)
                if names is None:
                    names = keys
                require(names == keys and all(x.startswith("e18-dev-") for x in keys), folder)
                winners = frozenset(x["name"] for x in rides if x["status"] == "SUCCESS")
                require(all(bool(x["success"]) == (x["name"] in winners) for x in rides), folder)
                cache[digest] = winners
            else:
                require(sha(path.read_bytes()) == digest, folder)
            wins = cache[digest]
            require(len(wins) == rec["dev"], folder)
            points.append(dict(point=folder, phase=i, online=rec["online"], dev=rec["dev"],
                stage=rec["stage"], weights=rec["weights"], won=wins))
    leader, = [p for p in points if p["point"] == LEADER]
    require(leader["dev"] == 49, LEADER)
    groups = defaultdict(list)
    for p in points:
        p["additional"] = len(p["won"] - leader["won"])
        p["missing"] = len(leader["won"] - p["won"])
        groups[p["dev"]].append(p)
    strata = {str(score):summary(v) for score,v in sorted(groups.items(), reverse=True)}
    donors = []
    for mode in (True, False):
        by_weight = set()
        for p in sorted(points, key=lambda x:(-x["dev"], -x["additional"], -x["stage"], x["point"])):
            if p["online"] != mode or not p["additional"] or p["weights"] in by_weight:
                continue
            require(sha((ROOT / p["point"] / "weights.pt").read_bytes()) == p["weights"], p["point"])
            by_weight.add(p["weights"])
            donors.append({k:v for k,v in p.items() if k != "won"})
            if len(by_weight) == 12:
                break
    return dict(reference=LEADER, weights=leader["weights"], first=80, last=end, min_dev=LOW,
        scope="Saved evaluations scoring at least 36 in the verified audits only. Include preparations with updates. "
              "Additional = solved in this evaluation, lost by phase 176. No per-map choices. "
              "At most 12 distinct weights per stratum selected by dev, additional, stage credit, path.",
        code=sha(Path(__file__).read_bytes()), audit=sha(src), all=summary(points),
        online=summary([p for p in points if p["online"]]), by_dev=strata, candidates=donors)


if __name__ == "__main__":
    assert len(sys.argv) == 2 and int(sys.argv[1]) >= 194
    end = int(sys.argv[1])
    obj = scan(end)
    dest = OUT / f"coverage-80-{end}.json"
    if not dest.exists():
        with dest.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
    require(json.loads(dest.read_bytes()) == obj, dest)
    print(obj["all"])
    print({k:v["extra"] for k,v in obj["by_dev"].items() if int(k)>=44})
    for mode in (True, False):
        print([(p["phase"],p["dev"],p["additional"],p["point"]) for p in obj["candidates"] if p["online"] == mode][:3])
