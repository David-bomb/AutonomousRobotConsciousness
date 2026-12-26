"""Сквозная проверка физики и регистрации новых сервисных задач без изменения каталога runs."""
import json
from review_revision import check_report
from pathlib import Path
import tempfile

from archive_achieved_peak import PARENT
from check_detour_report import write
import family_report
from protocol import HERE, course, digest, read
from service_goal_holdout import OUT
import verify_series


def main():
    dataset = read(OUT/"train.json")
    key = digest(OUT/"train.json")
    for resolver in (family_report.service_goal_tasks, verify_series.service_goal_tasks):
        assert all(resolver(key)["service-goal-"+k] == rows for k,rows in dataset.items())
        try:
            resolver("0"*64)
        except AssertionError:
            pass
        else:
            raise AssertionError("Wrong service bank digest accepted")
    base = read(PARENT/"summary.json")
    checks = {}
    with tempfile.TemporaryDirectory() as temp:
        for band,rows in dataset.items():
            tapes = read(OUT/"baseline"/"train"/(band+".json"))
            groups = []
            seen = set()
            count = wins = 0
            branch = Path(temp)/band
            folder = branch/"physical-audit"
            for row,ride in zip(rows,tapes,strict=True):
                env = course.CourseRide(row)
                for i,act in enumerate(ride["commands"],1):
                    assert env.step(int(act))[1] == (i==ride["steps"])
                assert env.record() == ride
                geometry = family_report.shape(row["grid"])
                if geometry in seen or len(seen)==4:
                    continue
                seen.add(geometry)
                count += ride["steps"]
                wins += ride["success"]
                groups.append(dict(group=len(groups)+1,task=row["task_id"],kind=band,rides=[ride],accepted=True,
                                   varying=False,wins=ride["success"],commands=count,updates=0))
            assert len(groups)==len(seen)==4
            cfg = dict(base["config"],group=1,service_goal_bank=key,budget=count)
            write(folder/"summary.json",dict(base,config=cfg,commands=count,groups=4,updates=0))
            (folder/"weights.pt").write_bytes((PARENT/"weights.pt").read_bytes())
            for split in ("dev","stage"):
                write(folder/split/"rides.json",read(PARENT/split/"rides.json"))
            (branch/"groups.jsonl").write_text("".join(json.dumps(g)+"\n" for g in groups),encoding="utf-8")
            report = family_report.audit(folder)
            assert report["train"]["wins"]==wins and report["distinct_geometries"]==report["distinct_tasks"]==4
            checks[band]=dict(physical_replays=len(tapes),physical_commands=sum(r["steps"] for r in tapes),
                              published_commands=count,published_wins=wins)
    assert family_report.audit(PARENT)==read(PARENT/"tape-audit.json")
    check_report(OUT/"report-check.json",dict(code=digest(Path(__file__)),bank=key,
                    readers={n:digest(HERE/n) for n in ("family_report.py","verify_series.py")},checks=checks))
    print("Physical service tapes",checks,flush=True)


if __name__=="__main__":
    main()
