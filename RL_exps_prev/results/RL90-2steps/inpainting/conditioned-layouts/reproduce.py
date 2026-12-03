"""Run an archived research command, using the unpacked local source geometries when present."""
from pathlib import Path
import runpy
import sys
import common

if __name__=="__main__":
    root=Path(__file__).resolve().parent;name=sys.argv[1];target=(root/name).resolve()
    assert target.parent==root and target.suffix==".py" and target!=Path(__file__).resolve()
    if (root/"fresh/train-000.jsonl").is_file():common.FRESH=root/"fresh"
    sys.argv=[str(target),*sys.argv[2:]];runpy.run_path(str(target),run_name="__main__")
