"""Однократное подключение зарегистрированных исследований на границе двух фаз очереди."""
import msvcrt
from pathlib import Path
import subprocess
import sys

from protocol import HERE, course, digest, read
from resume_program import ensure_idle

OUT = HERE/"admitted-boundary"
PHASES = (
    ("early_service_goals.py", "service-goal-holdout/first-budget-registration.json", "service-goal-holdout/first-budget.json"),
    ("achieved_diversity_training.py", "achieved-goal-diversity/training-registration.json", "achieved-goal-diversity/complete.json"),
    ("long_achieved_study.py", "long-achieved/training-registration.json", "long-achieved/complete.json"),
    ("service_goal_course.py", "service-goal-holdout/training-registration.json", "service-goal-holdout/complete.json"),
    ("shared_prefix_training.py", "shared-prefix-signal/training-registration.json", "shared-prefix-signal/complete.json"),
    ("service_decision_student.py", "service-decision-student/training-registration.json", "service-decision-student/complete.json"),
    ("refresh_native_training.py", "native-archive-256/training-registration.json", "native-archive-256/complete.json"),
)


def register():
    assert digest(HERE/"long_achieved_study.py") == read(HERE/"long-achieved/training-registration.json")["driver"]
    checks = ["service-goal-holdout/schedule-check.json", "service-goal-holdout/report-check.json",
              "achieved-goal-diversity/training-check.json", "long-achieved/schedule-check.json",
              "shared-prefix-signal/training-check.json", "service-decision-student/check.json", "native-archive-256/training-check.json"]
    spec = dict(driver=digest(Path(__file__)), entry=digest(HERE/"long_achieved_course.py"), 
                boundary="achieved-continuation/complete.json", checks={p:digest(HERE/p) for p in checks},
                phases=[dict(script=s, code=digest(HERE/s), registration=r, receipt=digest(HERE/r), marker=m) for s,r,m in PHASES],
                rule="The active coordinator keeps its exclusive file lock. Admit sequential subprocesses after the exact-Adam continuation has finished, at the entry to the distance course. Replay frozen leaders after each phase. Stop immediately for a verified dev target.")
    course.register(OUT/"registration.json", spec)
    return spec


def requested():
    if not (OUT/"registration.json").exists() or (OUT/"complete.json").exists():
        return False
    if not (HERE/"achieved-continuation/complete.json").exists():
        return False
    with (HERE/"resume-program.lock").open("r+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as err:
            if err.errno not in (13, 36):
                raise
            return True
        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    return False


def execute():
    spec = register()
    lockfile = OUT/"admission.lock"
    with lockfile.open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            ensure_idle()
            for phase in spec["phases"]:
                if (HERE/"verified-target.json").exists():
                    return
                marker = HERE/phase["marker"]
                if not marker.exists():
                    print("Подключена фаза", phase["script"], flush=True)
                    subprocess.run([sys.executable, "-B", "-u", str(HERE/phase["script"])], check=True)
                    if (HERE/"verified-target.json").exists():
                        return
                read(marker)
                subprocess.run([sys.executable, "-B", "-u", str(HERE/"replay_leader.py")], check=True)
            course.register(OUT/"complete.json", dict(registration=digest(OUT/"registration.json"),
                            markers={p["marker"]:digest(HERE/p["marker"]) for p in spec["phases"]}))
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == "__main__":
    if sys.argv[1:] != ["--register"]:
        raise SystemExit("Use the existing serialized coordinator")
    register()
