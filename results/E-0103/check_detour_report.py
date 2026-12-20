"""Проверка сквозного учёта пар с обходом на физических поездках вне каталога runs."""
import json
from review_revision import check_report
from pathlib import Path
import tempfile

from archive_achieved_peak import PARENT
from detour_varied_goals import OUT
import family_report
from protocol import HERE, course, digest, read
import verify_series


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding="utf-8")


def main():
    weight=PARENT/"weights.pt"
    base=read(PARENT/"summary.json")
    bank_hash=digest(OUT/"train.json")
    checks={}
    for resolver in (family_report.detour_tasks,verify_series.detour_tasks):
        assert len(resolver(bank_hash)["detour-outward"])==607
        try: resolver("0"*64)
        except AssertionError: pass
        else: raise AssertionError("Wrong bank digest accepted")
    with tempfile.TemporaryDirectory() as temp:
        for band,rows in read(OUT/"train.json").items():
            records=read(OUT/"baseline"/"train"/band/"0000.json")
            branch=Path(temp)/band
            folder=branch/"4"
            ridelist=[]
            commands=wins=0
            for row,ride in zip(rows[:4],records[:4],strict=True):
                env=course.CourseRide(row)
                for j,a in enumerate(ride["commands"],1):
                    assert env.step(int(a))[1]==(j==ride["steps"])
                assert env.record()==ride
                commands+=ride["steps"]
                wins+=ride["success"]
                ridelist.append(dict(group=len(ridelist)+1,rides=[ride],task=row["task_id"],kind=band,accepted=True,
                                     varying=False,wins=ride["success"],commands=commands,updates=0))
            cfg=dict(base["config"],group=1,detour_bank=bank_hash,budget=commands)
            write(folder/"summary.json",dict(base,config=cfg,commands=commands,groups=4,updates=0))
            (folder/"weights.pt").write_bytes(weight.read_bytes())
            for split in ("dev","stage"): write(folder/split/"rides.json",read(PARENT/split/"rides.json"))
            (branch/"groups.jsonl").write_text("".join(json.dumps(r)+"\n" for r in ridelist),encoding="utf-8")
            audit=family_report.audit(folder)
            assert audit["train"]["wins"]==wins and audit["distinct_tasks"]==audit["distinct_geometries"]==4
            checks[band]=dict(rides=4,commands=commands,wins=wins)
    assert family_report.audit(PARENT)==read(PARENT/"tape-audit.json")
    check_report(OUT/"report-check.json",dict(driver=digest(Path(__file__)),publication=digest(HERE/"family_report.py"),
                    full_audit=digest(HERE/"verify_series.py"),checks=checks,previous=digest(PARENT/"tape-audit.json")))
    print("Both readers reject a wrong digest; physical rows",checks,flush=True)


if __name__=="__main__": main()
