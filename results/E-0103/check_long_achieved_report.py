"""Проверить публикацию новой разрешённой выборки вне каталога измеренных запусков."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from review_revision import check_report
from pathlib import Path
import tempfile

from archive_achieved_peak import PARENT
import family_report
from long_achieved_data import OUT
from protocol import HERE, course, digest, read


def main():
    before=OUT/"family-report-before.py"
    spec=spec_from_file_location("e103_before_long_goals",before)
    old=module_from_spec(spec)
    spec.loader.exec_module(old)
    old.HERE=HERE
    weight=PARENT/"weights.pt"
    base=read(PARENT/"summary.json")
    pairs=read(OUT/"inventory.json")["cases"]
    tid=next(iter(pairs))
    case=read(OUT/"cases"/(tid+".json"))["pair"]
    cfg=dict(base["config"],group=4,long_achieved_bank=digest(OUT/"train.json"),budget=1)
    def write(path,obj):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(obj),encoding="utf-8")
    checks={}
    with tempfile.TemporaryDirectory() as temp:
        for band in ("near","far"):
            row,ride=case[band]["task"],case[band]["record"]
            # Use eight real replays, four in each isolated smoke fixture.
            for _ in range(4):
                env=course.CourseRide(row)
                for j,a in enumerate(ride["commands"],1):
                    assert env.step(int(a))[1]==(j==ride["steps"])
                assert env.record()==ride
            branch=Path(temp)/band
            folder=branch/"1"
            write(folder/"summary.json",dict(base,config=cfg,commands=4*ride["steps"],groups=1,updates=0))
            (folder/"weights.pt").write_bytes(weight.read_bytes())
            for split in ("dev","stage"): write(folder/split/"rides.json",read(PARENT/split/"rides.json"))
            write(branch/"groups.jsonl",dict(group=1,rides=[ride]*4,task=row["task_id"],kind=band,accepted=True,
                                             varying=False,wins=4,commands=4*ride["steps"],updates=0))
            failed=False
            try: old.audit(folder)
            except KeyError as e: failed=e.args==(row["task_id"],)
            assert failed
            report=family_report.audit(folder)
            assert report["train"]["wins"]==4 and report["distinct_geometries"]==report["distinct_tasks"]==1
            invalid=read(folder/"summary.json")
            invalid["config"]["long_achieved_bank"]="0"*64
            write(folder/"summary.json",invalid)
            try: family_report.audit(folder)
            except ValueError: pass
            else: raise AssertionError("Wrong bank digest was accepted")
            checks[band]=4
    reference=family_report.audit(PARENT)
    assert reference==read(PARENT/"tape-audit.json")
    check_report(OUT/"report-check.json",dict(source=digest(Path(__file__)),previous=digest(before),
        reporter=digest(HERE/"family_report.py"),full_audit=digest(HERE/"verify_series.py"),examples=checks,
        unchanged_existing_snapshot=digest(PARENT/"tape-audit.json"),old_missing_task_reproduced=True,wrong_hash_rejected=True))
    print("New bank publication checked",checks,flush=True)


if __name__=="__main__":
    main()
