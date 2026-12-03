"""Copy the exact registered wave 4 bytes to the corresponding Diplom branch and verify them."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from prepare_wave3 import HERE, ROOT, DIP, digest


def install(src, target, expected, *, previous=...):
    if digest(src) != expected:
        raise ValueError(f"Source differs from its registration: {src}")
    if target.is_file() and digest(target) == expected:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, prefix=target.name+".", suffix=".staging", delete=False) as stream:
        temp = Path(stream.name)
    try:
        shutil.copyfile(src, temp)
        if digest(temp) != expected:
            raise ValueError(f"Source changed while publishing: {src}")
        if previous is not ... and (digest(target) if target.is_file() else None) != previous:
            raise ValueError(f"Publication target changed since preflight: {target}")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def main():
    assert subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip()=="RL-2steps"
    source = HERE/"wave4"
    remote = DIP/"wave4"
    manifest = json.loads((source/"seal.json").read_bytes())
    for name, expected in manifest["files"].items():
        target = (remote/name).resolve()
        if not target.is_relative_to(DIP.resolve()):
            assert target.is_relative_to(ROOT.resolve()) and digest(target)==expected, name
        else:
            src=(source/name).resolve()
            assert src.is_relative_to(HERE)
            install(src,target,expected)
    for name in ["wave4/seal.json","wave4-plan.json","wave4-decision.json","prepare_wave4.py","prepare_wave3.py",
                 "stage_wave4.py","run_frozen_blocks.py","wave3-plan.json","wave3-decision.json","wave3_entry.py",
                 "wave4-training/C.jsonl","wave4-training/D.jsonl","wave5-plan.json"]:
        install(HERE/name,DIP/name,digest(HERE/name))
    print("Verified",len(manifest["files"]),"registered files",digest(remote/"seal.json"))


if __name__=="__main__":
    main()
