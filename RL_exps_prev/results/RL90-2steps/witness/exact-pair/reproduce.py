"""Replay the training experiment from either repository's layout."""
from pathlib import Path
import runpy
import sys

here = Path(__file__).resolve().parent
base = next(p for p in (here.parents[1], here.parents[1] / "diplom-rl90")
            if (p / "survey/global_atlas.py").is_file())
sys.path.insert(0, str(base / "survey"))
runpy.run_path(str(here / "measure.py"), run_name="__main__")
