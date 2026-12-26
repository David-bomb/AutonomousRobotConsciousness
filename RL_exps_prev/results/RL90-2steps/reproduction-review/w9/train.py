"""Run the historical optimizer, training pick and topology prior in clean local directories."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from backup import HERE, DIP, RL, MANIFEST


def run(component):
    if not MANIFEST.is_file():
        raise ValueError("Verify the rollback before training")
    out = HERE / "trained" / component
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, DIPLOM_ROOT=str(DIP), PYTHONDONTWRITEBYTECODE="1")
    if component == "joint":
        shutil.copyfile(RL/"transfer/topology/experiment/fit_prior.py", out/"fit_prior.py")
        subprocess.run([sys.executable, "-B", str(out/"fit_prior.py")], env=env, check=True)
        return
    source = RL/"transfer/first-choice"
    for name in ("first_policy.py", "trials.py", "train_select.py"):
        shutil.copyfile(source/name, out/name)
    with zipfile.ZipFile(source/"training-samples.zip") as features:
        (out/"samples").mkdir()
        for name in features.namelist():
            if Path(name).name != name or not name.endswith(".npz"):
                raise ValueError(name)
            (out/"samples"/name).write_bytes(features.read(name))
    # Fit checks that each recorded training episode exists before using its NPZ features.
    with zipfile.ZipFile(source/"physical-episodes.zip") as records:
        (out/"fit").mkdir()
        for name in records.namelist():
            path = Path(name)
            if len(path.parts) == 2 and path.parts[0] == "fit" and path.suffix == ".json":
                (out/path).write_bytes(records.read(name))
    for phase in ("fit", "pick"):
        subprocess.run([sys.executable, "-B", str(out/"train_select.py"), phase], env=env, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("component", choices=("first", "joint"))
    run(p.parse_args().component)
