"""Reject reads of historical answers by the official evaluation and each spawned worker."""
from functools import lru_cache
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT.parents[1]
DIP = Path("C:/Users/David/University/Diplom/results/RL90-2steps")
blocked = [d/name for d in (LAB,DIP) for name in
           ("first-central","fresh-seven-runs","wave4-control","wave9-control",
            "wave9-decision.json","wave9-journal-replay.json","topology-central","wave9/selection.json")]
blocked += [ROOT/"rollback.zip",ROOT/"original-sha256.json",
            DIP/"transfer/first-choice/frozen.pt",DIP/"transfer/topology/primary/maps.bin",
            DIP/"transfer/first-choice/physical-episodes.zip"]
if os.environ.get("W9_REPRO_BRANCH")=="retrained-parent":
    blocked += [ROOT/"trained/first",ROOT/"new-control",ROOT/"new-selection",ROOT/"comparison.json"]


@lru_cache(1024)
def reject(path):
    resolved = Path(path).resolve()
    if any(resolved==b or b in resolved.parents for b in blocked):
        raise PermissionError("Historical W9/W4 results unavailable to new measurement: "+str(resolved))


def audit(event, args):
    if event=="open" and isinstance(args[0], (str,bytes)):
        reject(os.fsdecode(args[0]))


sys.addaudithook(audit)
