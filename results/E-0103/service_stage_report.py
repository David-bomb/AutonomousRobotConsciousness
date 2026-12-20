"""Вторичная проверка фазы 63 по сохранённым командам. В оценку весов не вмешивается."""
from collections import Counter
import json
from pathlib import Path
from protocol import HERE, course, digest, read
from service39_inspection import side
from verify_series import evaluate

OUT=HERE/"service-stage"
ADMISSION=read(OUT/"first-turn-v2/admission.json")


def verify(point,rows,ids):
    f=HERE/point["folder"]
    assert read(f/"service-metrics.json")==point and f.parent.parent==HERE/"runs"
    s=read(f/"summary.json")
    c=s["config"]
    assert c==point["config"] and c["study"]==ADMISSION["registration"]
    assert evaluate(f,s,ids,rows)==point["weights"]
    stages={t["name"]:t for t in read(f/"stage/rides.json")}
    assert s["skills"]==point["skills"]
    m=point["metrics"]
    counts=Counter()
    for label,group in m["groups"].items():
        subset=[x for x in rows.values() if f'{x["stage"]}-{x["group"]}'==label]
        assert len(subset)==5
        rec=[stages[x["name"]] for x in subset]
        if subset[0]["required"]:
            assert all(x["required"] for x in subset)
            # side returns a sparse mapping. A cold policy can miss every junction.
            independent=Counter(side(subset,rec))
            assert independent["at_junction"]==group["decisions"]
            assert independent["turned"]==group.get("first_turn",0)
            assert group.get("first_turn",0)<=group["turned"]<=group["decisions"]<=group["reached"]
            assert group["returned"]<=group["first_site"]<=group["turned"]
            counts.update(group)
        else:
            assert all(not x["required"] for x in subset)
            counts.update(extra=group["unnecessary"],optional=group["qualified"],optional_n=5)
    assert counts["total"]==30 and counts["optional_n"]==10
    assert counts["qualified"]+counts["optional"]==sum(s["skills"][3:5])
    tr=point["training"]
    a=read(f/"tape-audit.json")
    assert tr["groups"]==s["groups"] and tr["failed"]==a["train"]["zero_finish_groups"]
    assert tr["visits"]==a["train"]["rides"] and tr["wins"]==a["train"]["wins"]
    assert tr["starts"]==a["distinct_tasks"] and a["train"]["commands"]==s["commands"]
    assert tr["geometries"]==a["distinct_geometries"]
    assert sum(v["n"] for v in point["probe"].values())==120
    return dict(folder=point["folder"],weights=s["weights"],arm=c["arm"],source=c["source_weights"],
                seed=c["seed"],method=c["method"],group=c["group"],budget=c["budget"],size=c["size"],
                commands=s["commands"],updates=s["updates"],dev=s["dev"],before=s["initial_dev"],
                skills=s["skills"],required=counts,passed=m["gates"],probes=point["probe"],
                groups=s["groups"],varied=a["train"]["varied"],failed=tr["failed"],starts=tr["starts"],
                geometries=tr["geometries"],retries=tr.get("retries",0),return_mean=tr["reward"]/tr["visits"])


def main():
    rows={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(rows)}
    design=read(OUT/"design.json")
    screen=read(OUT/"screen.json")
    winner=screen["selected"]
    points={}
    groups=[]
    for arm,records in screen["arms"].items():
        assert arm in [design["baseline"],*design["variants"]]
        for p in records:
            assert p["config"]["arm"]==arm
            points[p["folder"]]=verify(p,rows,ids)
    for i,expected in enumerate(design["pairs"],1):
        path=OUT/f"pair-{i:02d}.json"
        if not path.exists(): break
        pair=read(path)
        assert pair["spec"]==expected
        row={}
        for arm in ("ordinary",winner):
            ordered=[verify(p,rows,ids) for p in pair["comparison"][arm]]
            assert [p["budget"] for p in ordered]==design["budgets"]
            assert all(p["arm"]==arm and [p["method"],p["group"],p["seed"]]==expected[1:] for p in ordered)
            row[arm]=[p["folder"] for p in ordered]
            for p in ordered:
                assert p["folder"] not in points
                points[p["folder"]]=p
        for a,b in zip(*row.values(),strict=True):
            for key in ("source","before","seed","method","group","budget"):
                assert points[a][key]==points[b][key]
        groups.append(dict(spec=expected,arms=row))
    if (OUT/"complete.json").exists():
        complete=read(OUT/"complete.json")
        assert complete["registration"]==ADMISSION["registration"] and complete["screen"]==digest(OUT/"screen.json")
        assert len(groups)==len(complete["pairs"])==len(design["pairs"])
        assert all(p["sha"]==digest(OUT/p["path"]) for p in complete["pairs"])
    last={}
    for p in points.values():
        last[p["folder"].rsplit("/",1)[0]]=p
    totals={k:sum(p[k] for p in last.values()) for k in ("commands","updates","groups","varied","failed")}
    print("checked",len(points),"branches",len(last),"winner",winner,"pairs",len(groups),"dev",max(p["dev"] for p in points.values()),totals)
    course.register(OUT/f"verified-{len(groups):02d}.json",dict(code=digest(Path(__file__)),winner=winner,totals=totals,
                    screen=digest(OUT/"screen.json"),pairs=groups,points=points))


if __name__=="__main__":
    main()
