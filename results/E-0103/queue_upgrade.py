"""Передать следующую естественную границу старой очереди обновляемому списку фаз."""
from pathlib import Path
import json
import msvcrt
import tempfile
from unittest.mock import patch

from protocol import HERE,course,digest,read
import resume_program as runner
from review_revision import original_digest

OUT=HERE/"queue-upgrade"


def register():
    science=read(HERE/"long-achieved-preparation/training-registration.json")
    assert science["driver"]==digest(HERE/"long_achieved_preparation_study.py")
    roster=read(HERE/"phase-roster.json")
    assert len({q[1] for q in roster})==len(roster) and all((HERE/q[2]).is_file() for q in roster)
    assert next(q[2] for q in roster if q[1]=="long-achieved-preparation/complete.json")=="long_achieved_preparation_study.py"
    assert next(q[2] for q in roster if q[1]=="long-achieved/complete.json")=="long_achieved_study.py"
    if not (OUT/"initial-roster.json").exists(): course.register(OUT/"initial-roster.json",roster)
    spec=dict(code=original_digest(Path(__file__)),old_runner=digest(OUT/"resume-before.py"),runner=original_digest(HERE/"resume_program.py"),
              archived_science=science["driver"],entry=digest(HERE/"long_achieved_preparation.py"),
              initial_roster=digest(OUT/"initial-roster.json"),previous_admission=digest(HERE/"admitted-boundary/registration.json"),
              design="The legacy outer supervisor keeps its existing exclusive lock. After the entire previously admitted sequence is complete, at its next natural entry to the long-distance preparation, use the additional exclusive dispatcher lock to adopt the canonical roster. Re-read the roster only after a child has finished, its completion/verified target receipt exists and leaders have been replayed. Fresh supervisors use the same dispatch loop. Each study still runs in its own sequential process. The distance preparation keeps its original exact scientific source, data and checkpoint format. Resuming a fresh supervisor after interruption uses the same canonical markers. Record the roster hash, scientific entry hash and terminal receipt per phase.")
    course.register(OUT/"registration.json",spec)


def armed():
    if not (OUT/"registration.json").exists() or (OUT/"complete.json").exists(): return False
    if not (HERE/"admitted-boundary/complete.json").exists() or (HERE/"verified-target.json").exists(): return False
    with (HERE/"resume-program.lock").open("r+b") as lock:
        try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as err:
            if err.errno not in (13,36): raise
            return True
        msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
    return False


def handoff():
    assert armed()
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    course.register(OUT/"entered.json",dict(registration=digest(OUT/"registration.json"),previous=digest(HERE/"admitted-boundary/complete.json")))
    runner.run_registered_phases()
    target=HERE/"verified-target.json"
    assert target.exists() or not runner.pending()
    course.register(OUT/"complete.json",dict(entered=digest(OUT/"entered.json"),target=digest(target) if target.exists() else None,
                    last_roster=digest(HERE/"phase-roster.json")))


def check():
    register()
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        roster=root/"phase-roster.json"
        a=["A","a.json","a.py"]
        b=["B","b.json","b.py"]
        c=["C","c.json","c.py"]
        for name in ("a.py","b.py","c.py"): (root/name).write_text(name,encoding="utf-8")
        roster.write_text(json.dumps([a,c]),encoding="utf-8")
        order=[]
        def fake(cmd,check,env=None):
            name=Path(cmd[-1]).name
            assert check and (name=="replay_leader.py" or env["E0103_PHASE_REPORT"]=="defer")
            order.append(name)
            if name=="a.py":
                roster.write_text(json.dumps([a,b,c]),encoding="utf-8")
                (root/"a.json").write_text("{}",encoding="utf-8")
            elif name=="b.py":
                (root/"verified-target.json").write_text('{"dev":50,"n":100}',encoding="utf-8")
            else: assert name=="replay_leader.py"
        with (patch.object(runner,"ROOT",root),patch.object(runner.subprocess,"run",fake),
              patch.object(runner,"checked_target",side_effect=digest),patch("family_report.publish") as publish):
            runner.run_registered_phases()
            assert publish.call_count==2
        assert order==["a.py","replay_leader.py","b.py","replay_leader.py"]
        events=[json.loads(line) for line in (root/"queue-upgrade/transitions.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [x["event"] for x in events]==["begin","end","begin","end"] and events[0]["roster"]!=events[-1]["roster"]
        assert events[-1]["receipt"]==digest(root/"verified-target.json")
        with (root/"dispatch-queue.lock").open("r+b") as lock:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            blocked=False
            with patch.object(runner,"ROOT",root):
                try: runner.run_registered_phases()
                except OSError: blocked=True
            assert blocked
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),added_between_phases=True,
                target_stops_next_phase=True,competing_dispatch_blocked=True,child_order=order))
    print("Queue handoff verified on isolated receipts",order,flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:]!=["--check"]: raise SystemExit("Use the existing serialized coordinator")
    check()
