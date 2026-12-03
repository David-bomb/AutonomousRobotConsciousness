"""Независимые зарегистрированные повторы второй волны, только E-0018 dev."""
import argparse
import os
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
sys.path.insert(0, str(RESULTS / "E-0022/evaluation"))
import repeat


BRANCHES = {
    "H14a": "E-0021/gating",
    "H14b": "E-0021/gating",
    "G06": "E-0021/conditional/guarded",
    "L06": "E-0021/learned-frontier",
}


def main(run):
    if repeat.sha(RESULTS / "E-0022/evaluation/repeat.py") != "817b72fed5bc1e6415cec4aaa28828556f9bb8069d29e7becbb1024b4cf6b862":
        raise ValueError("Изменился исходник независимого оценщика")
    repeat.BRANCH[run] = BRANCHES[run]
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    out = HERE / run
    out.mkdir()
    repeat.save(out / "started.json", dict(run=run, dev_sha256=repeat.DEV_SHA, utc_epoch=time.time(),
                                          entrypoint_sha256=repeat.sha(Path(__file__)),
                                          pins_sha256=repeat.sha(HERE / (run + "-pins.json"))))
    try:
        repeat.replay(run, out)
    except BaseException as exc:
        repeat.save(out / "failed.json", dict(exception=repr(exc)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=BRANCHES)
    main(parser.parse_args().run)
