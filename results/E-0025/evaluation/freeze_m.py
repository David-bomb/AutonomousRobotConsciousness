"""Проверка отбора M03 без физики. Подготовить входы для единственного M04."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from repeat_dev import RESULTS, DEV_HASH, OBS_HASH, rows, sha, save, keyed

arm=RESULTS/"E-0025"
runs=arm/"runs"
freeze=runs/"M03/frozen.pt"
base=RESULTS/"E-0020/itinerary/runs/I02/frozen.pt"
author=json.loads((runs/"M03/inputs.json").read_bytes())
assert author["banks"]["dev"]==DEV_HASH
pinned={RESULTS/"E-0018/policy.py":OBS_HASH}
for n,h in author["sha256"].items():
    p=base if n=="frozen.pt" else arm/n
    assert sha(p)==h
    pinned[p]=h
rebuild=json.loads((arm/"evaluation/native-build.json").read_bytes())
assert rebuild["rebuilt"]==rebuild["published"]==pinned[arm/"lattice.dll"]
snapshots={}
for update in (4,8):
    tag=f"rl-{update:02}"
    items=keyed(rows(runs/"M03"/(tag+".jsonl")))
    score=sum(v["status"]=="SUCCESS" for v in items.values())
    target=sum(v["status"]=="SUCCESS" and v["family"] in {"trees","mazes"} for v in items.values())
    snapshots[tag]=(score,target,-update)
winner=max(snapshots,key=snapshots.get)
ref=runs/"M03"/(winner+".jsonl")
assert sha(freeze)==sha(runs/"M02T"/(winner+".pt"))
historic=keyed(rows(RESULTS/"E-0020/itinerary/runs/I02/rl-08.jsonl"))
baseline=keyed(rows(runs/"M00/initial.jsonl"))
assert all(v["moves"]==historic[n]["moves"] and v["status"]==historic[n]["status"] for n,v in baseline.items())
for p in (ref,freeze):
    pinned[p]=sha(p)
rel=lambda p:p.relative_to(RESULTS).as_posix()
spec=dict(arm="E-0025",run="M04",actor=rel(arm/"policy_impl.py"),weights=rel(freeze),reference=rel(ref),
          selected=winner,score_target_tiebreak=snapshots,inputs={rel(p):h for p,h in pinned.items()})
save(arm/"evaluation/intake.json",spec)
print(winner,snapshots)

