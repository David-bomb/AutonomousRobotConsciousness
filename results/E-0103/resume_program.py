"""Состояние и последовательное возобновление зарегистрированных фаз E-0103 из корня лаборатории."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import journal_io
import msvcrt
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def last_transition():
    log=ROOT/"queue-upgrade/transitions.jsonl"
    last=None
    for row in journal_io.rows(log,allow_tail=True):
        last=row
    return last


def extra_admissions(limit):
    # Read only phase admissions. An old roster cannot tell us which later entries went missing.
    extras={}
    for folder in ROOT.iterdir():
        if (folder.name.startswith(("owner-test-", "validation-", "diverse-", "holdout-"))
                or folder.name=="service-goal-holdout" or not folder.is_dir()):
            continue
        record=folder/"admission.json"
        if not record.is_file():
            continue
        index=read(record).get("index")
        if type(index) is int and index>limit:
            if index in extras:
                raise ValueError(f"Conflicting admissions for phase {index}")
            extras[index]=folder
    return extras


def checked_roster(phases,prior):
    # Expansion is allowed after the admitted prefix. A stale copy must never shorten it.
    def roster_hash(limit):
        raw=(json.dumps(phases[:limit],ensure_ascii=False,indent=2)+"\n").encode()
        return sha256(raw).hexdigest()
    if len(phases)<prior["count"] or roster_hash(prior["count"])!=prior["sha256"]:
        raise ValueError("Changed or truncated registered phase roster")
    revision=read(ROOT/"phase-code-revision.json")
    additions=extra_admissions(prior["count"])
    if any(i>len(phases) for i in additions):
        raise ValueError("Roster omits an admitted phase")
    previous=roster_hash(prior["completed"])
    for i,entry in enumerate(phases[prior["completed"]:],prior["completed"]+1):
        _,marker,script=entry
        folder=(ROOT/marker).parent
        if (folder.parent!=ROOT or Path(script).name!=script or not (folder/"admission.json").is_file()
                or (i>prior["count"] and additions.get(i)!=folder)):
            raise ValueError(f"Unregistered queue entry {i}")
        admission=read(folder/"admission.json")
        current=roster_hash(i)
        signature=sha256((folder/"registration.json").read_bytes()).hexdigest()
        driver=sha256((ROOT/script).read_bytes()).hexdigest()
        code=revision["code"].get(script) if i<=prior["count"] else None
        original=code["before"] if code else driver
        backup=folder/"roster-before.json"
        if (admission["index"]!=i or admission["entry"]!=list(entry) or admission["previous"]!=previous
                or admission["roster"]!=current or admission["registration"]!=signature
                or (i<=prior["count"] and revision["registrations"].get(folder.name)!=signature)
                or (i>1 and admission["after"]!=phases[i-2][2])
                or not backup.is_file() or sha256(backup.read_bytes()).hexdigest()!=previous
                or read(folder/"registration.json")["driver"]!=original or (code and driver!=code["after"])
                or admission["check"]!=sha256((folder/"check.json").read_bytes()).hexdigest()
                or read(folder/"check.json")["registration"]!=signature):
            raise ValueError(f"Queue entry {i} differs from its admission")
        previous=current


def dispatch_history(phases=None):
    log=ROOT/"queue-upgrade/transitions.jsonl"
    entries=list(journal_io.rows(log,allow_tail=True))
    binding=ROOT/"review-20261216/queue-bindings.json"
    if not binding.exists() and not (log.parent/"registration.json").exists():
        return entries,{}
    if sha256(binding.read_bytes()).hexdigest()!="d301e7224609cbab961804df6d25220e9fd9fcf08bf7e0e037927b6ab9816580":
        raise ValueError("Changed legacy queue bindings")
    prior=read(binding)
    if phases is not None:
        checked_roster(phases,prior["roster"])
    encoded=json.dumps(entries[:prior["prefix"]],sort_keys=True,ensure_ascii=True).encode()
    if sha256(encoded).hexdigest()!=prior["sha256"]:
        raise ValueError("Changed historical dispatch transitions")
    # Nine earlier launches were superseded before publication. Their records stay on disk.
    return [r for i,r in enumerate(entries,1) if i not in prior["superseded"]],prior["legacy"]


def measurement_time(folder, point, proof):
    """One matching measurement, from the owning queue interval, may stop a phase."""
    local=ROOT/"service-skills-v1"
    ledger=local if folder.is_relative_to(local) else ROOT
    name=folder.relative_to(ledger).as_posix()
    matches=[item for item in journal_io.rows(ledger/"events.jsonl")
             if item.get("folder")==name and (item["event"]=="measured" or item["event"].endswith("-measured"))]
    if not matches and "cfg" not in proof:
        # Standalone CPU-only fusions without a preparation event date the replay itself.
        return proof.get("verified_at")
    if len(matches)!=1:
        raise ValueError(f"Target needs one measurement event for {name}")
    event=matches[0]
    if "cfg" in proof:
        body={k:v for k,v in event.items() if k not in ("folder","event","time")}
        if event["event"]!="measured" or body!=point:
            raise ValueError("Target measurement differs from the frozen summary")
    elif (event["dev"]!=point["dev"] or event["stage"]!=point["stage"]
            or event.get("weights",point["weights"])!=point["weights"]):
        raise ValueError("Prepared target differs from the measurement")
    return event["time"]


def dispatch_time(stamp):
    if not isinstance(stamp,str):
        raise ValueError("Missing dispatch timestamp")
    moment=datetime.fromisoformat(stamp)
    if moment.tzinfo is None:
        raise ValueError("Dispatch timestamp requires a time zone")
    return moment


def check_phase_time(stamp, signature):
    entries,_=dispatch_history()
    if not entries or not stamp:
        raise ValueError("Unbound target measurement")
    end=entries[-1]
    if end["event"]=="end":
        if len(entries)<2 or end["receipt"]!=signature or entries[-2]["marker"]!=end["marker"]:
            raise ValueError("Wrong closing phase for target")
        start=entries[-2]
        limit=dispatch_time(end.get("time"))
    else:
        start=end
        limit=datetime.now(timezone.utc)
    if (start["event"]!="begin" or not start.get("time")
            or not dispatch_time(start["time"])<=dispatch_time(stamp)<=limit):
        raise ValueError("Target was measured outside the active phase")


def checked_target(target):
    """Verify the exact frozen experiment that produced the stop signal."""
    import night
    from protocol import DEV,digest
    raw=target.read_bytes()
    proof=json.loads(raw)
    if (proof.get("n")!=100 or type(proof.get("dev")) is not int or not 50<=proof["dev"]<=100
            or proof.get("bank")!=digest(DEV)):
        raise ValueError("Invalid target receipt")
    cfg=proof.get("cfg")
    if cfg is not None:
        branch=night.key(cfg)
        if Path(branch).name!=branch or type(cfg.get("budget")) is not int or cfg["budget"]<1:
            raise ValueError("Invalid target branch")
        path=Path("runs")/branch/str(cfg["budget"])
        folder=ROOT/proof.get("folder",path)
        if folder not in (ROOT/path,ROOT/"service-skills-v1"/path):
            raise ValueError("Wrong target branch")
    else:
        # Standalone initializations produce an independent CPU replay receipt.
        name=proof.get("folder",proof.get("source"))
        if not isinstance(name,str) or not name:
            raise ValueError("Missing target folder")
        folder=ROOT/name
    if not folder.resolve().is_relative_to(ROOT.resolve()) or not (folder/"summary.json").is_file():
        raise ValueError("Missing target measurement")
    point=read(folder/"summary.json")
    if (point["dev"]!=proof["dev"] or point["weights"]!=proof.get("weights")
            or digest(folder/"dev/rides.json")!=proof.get("tape")
            or sum(r["steps"] for r in read(folder/"dev/rides.json"))!=proof.get("commands")):
        raise ValueError("Target is not bound to the measured result")
    if cfg is not None:
        if read(folder/"config.json")["config"]!=cfg or point["config"]!=cfg:
            raise ValueError("Wrong target configuration")
    else:
        from replay_leader import checked_receipt
        replay=checked_receipt(folder,point,read(folder/"dev-native-cpu-replay.json"))
        if (any(proof.get(k)!=v for k,v in replay.items()) or proof.get("config",point["config"])!=point["config"]):
            raise ValueError("Target differs from independent CPU replay")
    signature=sha256(raw).hexdigest()
    check_phase_time(measurement_time(folder,point,proof),signature)
    night.checked_score(folder,point)
    return signature


def pending(phases=None):
    phases=read(ROOT/"phase-roster.json") if phases is None else phases
    roster={m:(t,s) for t,m,s in phases}
    if len(roster)!=len(phases):
        raise ValueError("Duplicate dispatch marker")
    entries,completed=dispatch_history(phases)
    target=ROOT/"verified-target.json"
    target_hash=checked_target(target) if target.exists() else None
    active=None
    closed=False
    previous=None
    for event in entries:
        stamp=dispatch_time(event.get("time"))
        if previous is not None and stamp<previous:
            raise ValueError("Dispatch transitions out of chronological order")
        previous=stamp
        marker=event["marker"]
        if (closed or marker in completed or roster.get(marker)!=(event["title"],event["script"])):
            raise ValueError(f"Unexpected dispatch phase: {marker}")
        if event["event"]=="begin" and active is None:
            active=event
            continue
        if (event["event"]!="end" or active is None
                or any(active.get(k)!=event.get(k) for k in ("title","marker","script","code","roster"))):
            raise ValueError(f"Unmatched dispatch transition: {marker}")
        completed[marker]=event["receipt"]
        closed=event["receipt"]==target_hash and target_hash is not None
        active=None
    if not completed.keys()<=roster.keys():
        raise ValueError("Completed dispatch phase missing from roster")
    if target_hash is not None and not closed and active is None:
        raise ValueError("Unbound target receipt")
    remaining=[]
    for title,marker,script in phases:
        path=ROOT/marker
        if active is not None and active["marker"]==marker:
            if sha256((ROOT/script).read_bytes()).hexdigest()!=active["code"]:
                raise ValueError("Changed driver during dispatch recovery")
            remaining.insert(0,(title,marker,script))
        elif marker in completed:
            receipt=target if target_hash and completed[marker]==target_hash else path
            if not receipt.is_file() or sha256(receipt.read_bytes()).hexdigest()!=completed[marker]:
                raise ValueError(f"Changed dispatch receipt: {marker}")
            read(receipt)
        elif path.exists():
            raise ValueError(f"Unbound dispatch receipt: {marker}")
        else:
            remaining.append((title,marker,script))
    return remaining


def status():
    phases=read(ROOT/"phase-roster.json")
    rest=pending(phases)
    summaries=[read(file) for file in (ROOT/"runs").glob("*/*/summary.json")]
    print("Завершено фаз",len(phases)-len(rest),"из",len(phases),"замороженных учебных снимков",len(summaries),
          "максимум dev",max(s["dev"] for s in summaries),flush=True)
    if (ROOT/"verified-target.json").exists():
        target=read(ROOT/"verified-target.json")
        if checked_target(ROOT/"verified-target.json")!=sha256((ROOT/"verified-target.json").read_bytes()).hexdigest():
            raise ValueError("Changed target during status check")
        print("Подтверждена цель",target["dev"],flush=True)
    else:
        print("Следующая незавершённая фаза",rest[0][0] if rest else "записанная очередь исчерпана",flush=True)
    return rest


def ensure_idle():
    for path in (ROOT/"runs").glob("*/branch.lock"):
        with path.open("rb") as file:
            try:
                msvcrt.locking(file.fileno(),msvcrt.LK_NBRLCK,1)
            except OSError as err:
                raise RuntimeError(f"Ветвь выполняется: {path.parent.name}") from err
            msvcrt.locking(file.fileno(),msvcrt.LK_UNLCK,1)


def run_registered_phases():
    """Вызывать только под эксклюзивной блокировкой внешнего координатора."""
    with (ROOT/"dispatch-queue.lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            _run_registered_phases()
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


def _run_registered_phases():
    from family_report import publish
    log=ROOT/"queue-upgrade"/"transitions.jsonl"
    # The dispatcher holds dispatch-queue.lock. A read-only status never repairs a log.
    with journal_io.writer(log):
        pass
    target=ROOT/"verified-target.json"
    while True:
        roster=(ROOT/"phase-roster.json").read_bytes()
        remaining=pending(json.loads(roster))
        if not remaining:
            return
        title,marker,script=remaining[0]
        last=last_transition()
        interrupted=last and last["event"]=="begin" and last["marker"]==marker
        if target.exists() and not interrupted:
            return
        ensure_idle()
        code=sha256((ROOT/script).read_bytes()).hexdigest()
        if interrupted:
            state=last
        else:
            state=dict(time=datetime.now(timezone.utc).isoformat(),title=title,script=script,marker=marker,
                       roster=sha256(roster).hexdigest(),code=code)
            with log.open("a",encoding="utf-8") as file:
                file.write(json.dumps(dict(state,event="begin"),ensure_ascii=False)+"\n")
        if not target.exists() and not (ROOT/marker).exists():
            print("Возобновляется",title,flush=True)
            subprocess.run([sys.executable,"-B","-u",str(ROOT/script)],check=True,
                           env=dict(os.environ, E0103_PHASE_REPORT="defer"))
        receipt=target if target.exists() else ROOT/marker
        if sha256((ROOT/script).read_bytes()).hexdigest()!=state["code"]:
            raise ValueError("Changed driver before publication")
        if receipt==target:
            checksum=checked_target(target)
        else:
            read(receipt)
            checksum=sha256(receipt.read_bytes()).hexdigest()
        publish()
        subprocess.run([sys.executable,"-B","-u",str(ROOT/"replay_leader.py")],check=True)
        if sha256(receipt.read_bytes()).hexdigest()!=checksum:
            raise ValueError("Changed receipt during publication")
        with log.open("a",encoding="utf-8") as file:
            file.write(json.dumps(dict(state,event="end",time=datetime.now(timezone.utc).isoformat(),
                                       receipt=checksum),ensure_ascii=False)+"\n")
        if target.exists():
            return


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true",help="возобновить после остановки прежних процессов")
    args=parser.parse_args()
    remaining=status()
    if not args.resume or not remaining:
        return
    lock_path=ROOT/"resume-program.lock"
    with lock_path.open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run_registered_phases()
            status()
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=="__main__":
    main()
