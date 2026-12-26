"""Reconcile the completed immutable OV01 trajectories after a reporting-file edit."""
import json
from collections import Counter
from pathlib import Path
import sys

arm=Path(__file__).resolve().parents[1]
r=arm.parent
sys.path.insert(0,str(r/"E-0025/evaluation"))
from repeat_dev import DEV, DEV_HASH, keyed, rows, sha, save

out=arm/"evaluation/OV01"
source=json.loads((out/"inputs.json").read_bytes())
spec=source["receipt"]
assert json.loads((out/"failed.json").read_bytes())["error"]=="AssertionError()"
assert sha(arm/"evaluation/intake.json")==json.loads((out/"started.json").read_bytes())["intake_sha256"]
assert sha(DEV)==source["dev_sha256"]==DEV_HASH
assert sha(r/"E-0025/evaluation/repeat_dev.py")==source["driver"]
physics={n:sha(r.parent/"maze"/(n+".py")) for n in source["physics"]}
assert physics==source["physics"]
changed={n:{"at_start":h,"now":sha(r/n)} for n,h in spec["inputs"].items() if sha(r/n)!=h}
assert set(changed)=={"E-0029/summarize.py"}
original=keyed(rows(r/spec["reference"]))
observed=keyed(rows(out/"outcomes.jsonl"))
panel=keyed(rows(DEV))
assert list(panel)==list(observed) and set(original)==set(observed)
for n,v in observed.items():
    assert panel[n]["family"]==v["family"] and len(v["moves"])==v["steps"]
    assert all(original[n][k]==v[k] for k in ("name","family","steps","success","status","refuels","repairs","moves"))
counts=Counter(t["status"] for t in observed.values())
families=Counter(t["family"] for t in observed.values() if t["success"])
report=dict(run="OV01",origin="offline reconciliation; original post-run assertion retained in failed.json",
            success=counts["SUCCESS"],matches=len(observed),mismatches=[],by_family=dict(sorted(families.items())),statuses=counts,
            outcomes_sha256=sha(out/"outcomes.jsonl"),changed_since_start=changed,physics=physics)
save(out/"reconciled-result.json",report)
print(report["matches"],counts,report["outcomes_sha256"])
