"""Replay the completed ledgers and audit the observation-only exclusion tests."""
from audit import run
from phase_stats import report
from phase_audit import main as contact_check
from proof_audit import run as path_check
from one_kind_check import main as one_kind

if __name__=="__main__":
    one_kind()
    for bank,file,mode in (("fit","fit-branches.jsonl","wave4"),("large","teacher-branches.jsonl","teacher"),
                           ("large","goal-branches.jsonl","goal"),("fit","station-options.jsonl","trips"),
                           ("fit","station-goal.jsonl","trips"),("large","warm-fuel.jsonl","trips"),
                           ("seq2","sealed-seq2.jsonl","trips"),("dev","sealed-dev.jsonl","trips")):
        run(bank,file,mode)
    for bank in ("seq2","dev"):report(bank,"sealed-"+bank+".jsonl",["wave4","sealed"])
    report("large","warm-fuel.jsonl",["wave4","svc-goal50","svc-goal80"])
    report("fit","station-goal.jsonl",["wave4","svc-goal50","svc-goal80"])
    path_check([("fit","fit-branches.jsonl","wave4"),("large","teacher-branches.jsonl","teacher")])
    contact_check("fit")
