"""Publish the training diagnostic and its exact physical evidence."""
import subprocess
from prepare_wave3 import HERE, DIP, ROOT, digest
from stage_wave4 import install

if __name__ == "__main__":
    assert subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"],
                                   text=True).strip() == "RL-2steps"
    source = HERE.parent / "diplom-rl90-witness/exact-pair"
    for name in ("measure.py", "reproduce.py", "check.py", "summary.json", "physical-trips.zip", "README.md"):
        install(source / name, DIP / "witness/exact-pair" / name, digest(source / name))
