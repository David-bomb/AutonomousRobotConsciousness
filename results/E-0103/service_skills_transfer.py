"""Сопоставление готовых поездок на учебной валидации сервисов и dev. Без симуляции."""
from collections import Counter
import sys
from pathlib import Path
from protocol import HERE, course, digest, read

VAL = HERE / "service-skills-v1" / "validation.json"
KINDS = HERE / "service-analysis-20261213" / "definitions.json"
DEST = HERE / "service-followup"
PHASES = {"177": "skillshift48", "181": "skillorder48"}


def by_name(rides, expected):
    by = {v["name"]: v for v in rides}
    assert len(by) == len(rides) == len(expected) and set(by) == set(expected)
    for v in rides:
        assert v["steps"] == len(v["commands"]) and v["success"] == (v["status"] == "SUCCESS")
    return by


def compare(rides, ref, labels):
    out = {}
    for kind in sorted(set(labels.values())) + ["all"]:
        names = {name for name, lab in labels.items() if kind in (lab, "all")}
        passed = {n for n in names if rides[n]["success"]}
        prior = {n for n in names if ref[n]["success"]}
        out[kind] = dict(n=len(names), wins=len(passed), gained=len(passed-prior), lost=len(prior-passed),
                         same=sum(rides[n]["commands"] == ref[n]["commands"] for n in names),
                         bumps=sum(rides[n]["bumps"] for n in names),
                         status=dict(Counter(rides[n]["status"] for n in names)))
    return out


def analyze(phase, online):
    folder = HERE / PHASES[phase]
    registration = read(folder / "registration.json")
    assert registration["skills_val"] == digest(VAL)
    vals = read(VAL)
    kinds = read(KINDS)
    assert kinds["dev"] == read(HERE / "data-check.json")["dev"]
    dev = {name: x["kind"] for name, x in kinds["maps"].items()}
    assert len(dev) == 100 and Counter(dev.values()) == kinds["categories"]
    skills = {row["name"]: row for group in vals.values() for row in group}
    assert len(skills) == 200 and all(len(v) == 40 for v in vals.values())
    assert all(v["family"] == f"svc1-{g}" for g, items in vals.items() for v in items)
    labels = {n: ("skip", "single", "double")[len(v["required"])] for n, v in skills.items()}
    assert Counter(labels.values()) == {"skip":40, "single":80, "double":80}
    families = {n: x["family"] for n, x in skills.items()}
    nominees = read(folder / "nominations.json")
    points = {}
    refs = {}
    tags = {}
    def check(path, point, group, arm, step):
        entry = read(path / "summary.json")
        raw = read(path / "service-assessment.json")
        assert entry["weights"] == raw["weights"] == point["weights"] == digest(path / "weights.pt")
        assert raw["bank"] == registration["skills_val"]
        val = by_name(raw["rides"], skills)
        assert all(v["geometry"] == skills[n]["geometry"] and families[n] == v["family"] for n, v in val.items())
        d = by_name(read(path / "dev/rides.json"), dev)
        assert sum(v["success"] for v in d.values()) == entry["dev"] == point["dev"]
        assert sum(v["success"] for v in val.values()) == raw["total"] == point["service"]
        assert sum(v["success"] for n,v in val.items() if labels[n] != "skip") == raw["mandatory"] == point["mandatory"]
        assert entry["stage"] == point["stage"]
        key = str(path.relative_to(HERE)).replace(chr(92), "/")
        if arm == "direct":
            assert group not in refs and step == 0
            refs[group] = (d, val, key)
        a,b,base = refs["prep"]
        c,e,other = refs[group]
        points[key] = dict(arm=arm, step=step, group=group, reference=base, control=other,
            weights=entry["weights"], source=digest(path/"summary.json"), assessment=digest(path/"service-assessment.json"),
            tape=digest(path/"dev/rides.json"), stage=entry["stage"], service=raw["total"], mandatory=raw["mandatory"],
            dev=compare(d,a,dev), skills=compare(val,b,labels), family=compare(val,b,families),
            matched_dev=compare(d,c,dev), matched_skills=compare(val,e,labels))
        assert raw["by"] == {k:v["wins"] for k,v in points[key]["family"].items() if k != "all"}
        assert key not in tags
        tags[key] = arm

    for p in sorted(nominees["points"], key=lambda x:x["step"]):
        check(folder / p["arm"] / str(p["step"]), p, "prep", p["arm"], p["step"])
    files = {f:digest(folder/f) for f in ("registration.json", "nominations.json")}
    assert len(points) == 1 + len(registration["arms"]) * len(registration["steps"])
    if online:
        result = read(folder / "complete.json")
        files["complete.json"] = digest(folder / "complete.json")
        assert result["registration"] == files["registration.json"]
        expected = {(tag,b) for tag in nominees["nominees"] for b in registration["online"]}
        assert {(p["origin"],p["budget"]) for p in result["outcomes"]} == expected
        for p in sorted(result["outcomes"] + result["repeat"], key=lambda x:x["step"]):
            tag = p["origin"]
            prep = nominees["nominees"][tag]
            path = HERE / "runs" / f"grpo-g4-{tag}-s{p['seed']}-elite-transfer" / str(p["budget"])
            cfg = read(path / "summary.json")["config"]
            assert prep["weights"] == cfg["source_weights"] and cfg["seed"] == p["seed"]
            assert prep["step"] == p["step"] and cfg["budget"] == p["budget"]
            check(path, p, f"{p['seed']}-{p['budget']}", prep["arm"], p["step"])
    output = DEST / f"service-{phase}-{'complete' if online else 'prep'}.json"
    course.register(output, dict(phase=int(phase), code=digest(Path(__file__)), inputs=files, dev=digest(KINDS),
        service=digest(VAL), points=points, design="Unchanged 144 for primary comparison. In matched_* compare direct at identical GRPO seed and budget. No model selection or updates."))
    print(output.name, len(points))
    for group in refs:
        selected = [(v["mandatory"],v["service"],v["dev"]["all"]["wins"],v["arm"],v["step"]) for v in points.values() if v["group"] == group]
        print(group, max(selected))


if __name__ == "__main__":
    assert len(sys.argv) == 3 and sys.argv[1] in PHASES and sys.argv[2] in ("prep","complete")
    analyze(sys.argv[1], sys.argv[2] == "complete")
