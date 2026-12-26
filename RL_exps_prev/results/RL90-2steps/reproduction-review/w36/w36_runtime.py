"""Create a dependency tree around the independently trained W36 model."""
import argparse
import json
import os
from pathlib import Path
import shutil
from prepare import DIPLOM, LAB, OUT, RUN, WIT, sha, write

BRANCH = os.environ.get("W36_BRANCH", "historical-parent")
assert BRANCH in ("historical-parent", "rebuilt-parent")
BRANCH_OUT = OUT / BRANCH
ROOT = BRANCH_OUT / "root"
RL = ROOT / "results/RL90-2steps"
RELEASE = RL / "wave36"


def workers(requested):
    limit=BRANCH_OUT/"worker-budget.json"
    return int(json.loads(limit.read_bytes())["workers"]) if limit.exists() else requested


def prepare(parent):
    prior = parent / "results/RL90-2steps/wave9"
    parent_seal = json.loads((prior/"seal.json").read_bytes())
    declared = {(prior/k).resolve():h for k,h in parent_seal["files"].items()}
    declared[(prior/"seal.json").resolve()] = sha(prior/"seal.json")
    for path,h in declared.items():
        assert sha(path)==h,path
    canonical = RUN / "wave36"
    manifest = json.loads((canonical/"seal.json").read_bytes())
    material = {}
    for k,h in {**manifest["files"],**manifest["extra_train"]}.items():
        if k in ("selection.json","nearest-frozen.pt"):
            continue
        source = (canonical/k).resolve()
        rel = source.relative_to(DIPLOM)
        peer = (parent/rel).resolve()
        # For rebuilt W9, take every member of its own verified seal, including
        # the reselected mode, spatial head and all actual inherited W4 files.
        if peer in declared:
            source = peer
            h = declared[peer]
        assert sha(source)==h,source
        target = ROOT / rel
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():
            os.link(source,target)
        assert sha(target)==h,target
        material[k] = h
    # A newly selected parent may have runtime entries outside the historical
    # child seal. Include the complete registered parent in the new deployment.
    additions = {}
    for src,h in declared.items():
        target = ROOT / src.relative_to(parent)
        key = os.path.relpath(target, RELEASE).replace("\\","/")
        if key in material:
            assert material[key]==h
            continue
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():
            os.link(src,target)
        assert sha(target)==h,target
        additions[key]=h
    # station_trials imports a training helper when building the frozen grid.
    # This DLL is not imported by the deployed station_policy loader.
    source=RUN/"margins/arrival-margin/margin_teacher.dll"
    target=RL/"margins/arrival-margin/margin_teacher.dll"
    if not target.exists():
        os.link(source,target)
    metadata=dict(parent=str(parent),seal=sha(prior/"seal.json"),files=material,selection_helper=sha(source))
    if additions:metadata["extra_runtime"]=additions
    write(BRANCH_OUT/"runtime-inputs.json",metadata)


def seal():
    cfg = json.loads((BRANCH_OUT/"pick-decision.json").read_bytes())
    assert cfg["sha256"]==sha(BRANCH_OUT/"nearest-frozen.pt")
    decision = json.loads((BRANCH_OUT/"promotion.json").read_bytes())
    source = RUN/"wave36"
    original = json.loads((source/"seal.json").read_bytes())
    packaged=RELEASE/"nearest-frozen.pt"
    if not packaged.exists():shutil.copyfile(BRANCH_OUT/"nearest-frozen.pt",packaged)
    assert sha(packaged)==cfg["sha256"]
    source_freeze=(sha(WIT/"freeze.json") if BRANCH=="historical-parent" else sha(BRANCH_OUT/"pick-decision.json"))
    held={s:[decision["scores"][s][k] for k in ("first","candidate")] for s in ("hold-1","hold-2")}
    registration=BRANCH_OUT/"wave36-candidates.json"
    write(registration,dict(parent=sha(RL/"wave9/seal.json"),weights=cfg["sha256"],frozen=source_freeze,
          plan=sha(LAB/"nearest-replication-plan.json"),held_used_for_selection=held,
          maps=sha(RUN/"transfer-banks-36/manifest.json"),routine=sha(LAB/"replicate_nearest.py"),
          trial=sha(LAB/"compare_probe.py")))
    selected=BRANCH_OUT/"wave36-decision.json"
    write(selected,dict(scores={s:decision["scores"][s] for s in ("dev","1","2","3","4")},
          promoted="nearest" if decision["promoted"] else None,parent_dev_exact=decision["baseline_dev_exact"],
          registration=sha(registration)))
    selection=dict(choice="nearest",source=source_freeze,decision=sha(selected))
    if not decision["promoted"]:selection["purpose"]="diagnostic after failed promotion"
    write(RELEASE/"selection.json",selection)
    additional=json.loads((BRANCH_OUT/"runtime-inputs.json").read_bytes()).get("extra_runtime",{})
    files = {k:sha(RELEASE/k) for k in (*original["files"],*additional)}
    write(RELEASE/"seal.json", {**original,"files":files})
    if BRANCH=="rebuilt-parent":
        lock=json.loads((BRANCH_OUT/"previous-config-lock.json").read_bytes())
        assert lock["selected_sha256"]==sha(RELEASE/"nearest-frozen.pt") and lock["parent"]==sha(RL/"wave9/seal.json")
        if not lock["same"]:
            alt=RL/"wave36-original-config"
            alt.mkdir(exist_ok=True)
            fixed=BRANCH_OUT/"original-config/nearest-frozen.pt"
            assert sha(fixed)==lock["fixed_sha256"]
            if not (alt/fixed.name).exists():shutil.copyfile(fixed,alt/fixed.name)
            for name in ("pick-maps.jsonl","hold-1-maps.jsonl","hold-2-maps.jsonl"):
                if not (alt/name).exists():shutil.copyfile(RELEASE/name,alt/name)
            write(alt/"selection.json",dict(purpose="fixed archived configuration with the rebuilt weights and parent",
                  config=lock["previous"],lock=sha(BRANCH_OUT/"previous-config-lock.json")))
            alt_files={key:sha(alt/key) for key in files}
            write(alt/"seal.json",{**original,"files":alt_files})
    print(BRANCH,"seal",sha(RELEASE/"seal.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["prepare","seal"])
    p.add_argument("--parent", type=Path,default=DIPLOM)
    a=p.parse_args()
    if a.phase=="prepare":
        assert BRANCH!="rebuilt-parent" or a.parent.resolve()!=DIPLOM.resolve()
        prepare(a.parent.resolve())
    else:
        seal()
