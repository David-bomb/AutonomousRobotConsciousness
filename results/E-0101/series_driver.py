"""Один процесс обучения на GPU. Переход к следующему методу по бинарному зачёту."""
import json
import os
import subprocess
import sys
import time
import traceback
from matrix import HERE, METHODS, RUNS


def save(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
    temp.replace(path)


def execute(script,*args):
    command=[sys.executable,"-B","-X","utf8",str(HERE/script),*args]
    with (HERE/"driver.log").open("a",encoding="utf-8",buffering=1) as log:
        log.write(f"\n{script} {' '.join(args)}\n")
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        save(HERE/"live.json",dict(pid=os.getpid(),child=child.pid,command=[script,*args],started=time.time()))
        status=child.wait()
    if status:
        raise RuntimeError(f"{script} {args} exited {status}")


def completed_decision(method):
    dest=HERE/"official"/method
    decision_file=dest/"decision.json"
    if not decision_file.exists():
        return None
    from qualify import verified_decision
    return verified_decision(dest)


def main():
    import msvcrt
    with (HERE/"driver.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        for method in METHODS:
            previous=completed_decision(method)
            if previous is not None:
                if previous["threshold_reached"]:
                    save(HERE/"series-result.json",dict(reason="threshold",method=method,decision=previous))
                    return
                continue
            names=[f"{method}-{s}-{lr}" for s,lr in RUNS]
            execute("matrix.py",method)
            if method=="sarsa":
                execute("consolidate.py")
                names.append("sarsa-retention-low")
            execute("families.py",method)
            names.append(f"{method}-families")
            execute("qualify.py",method,*names)
            decision=completed_decision(method)
            print(method,decision,flush=True)
            if decision["threshold_reached"]:
                save(HERE/"series-result.json",dict(reason="threshold",method=method,decision=decision))
                return
        save(HERE/"series-result.json",dict(reason="registered runs finished; verify coverage and diagnose remaining variants",methods=METHODS))


if __name__=="__main__":
    try:
        main()
    except Exception:
        save(HERE/f"failure-{time.time_ns()}.json",dict(traceback=traceback.format_exc()))
        raise
