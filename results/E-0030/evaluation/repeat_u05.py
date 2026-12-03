"""После выбора U04 воспроизвести его замороженную политику на E-0018 dev."""
import json
import os
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
BRANCH = HERE.parent
RESULTS = BRANCH.parent
sys.path.insert(0, str(RESULTS / "E-0022/evaluation"))
import repeat


def main():
    if repeat.sha(RESULTS / "E-0022/evaluation/repeat.py") != "817b72fed5bc1e6415cec4aaa28828556f9bb8069d29e7becbb1024b4cf6b862":
        raise ValueError("Версия независимого оценщика")
    runs = BRANCH / "runs"
    scores = [json.loads(line) for line in (runs / "U04/scores.jsonl").read_bytes().splitlines()]
    tags = ["rl-04", "rl-08", "rl-12"]
    if [r["tag"] for r in scores] != tags:
        raise ValueError("U04 не завершён")
    choice = max(scores, key=lambda x: (x["success"], -x["successful_steps"], -tags.index(x["tag"])))
    tag = choice["tag"]
    w = "runs/U04/frozen.pt"
    ref = f"runs/U04/{tag}.jsonl"
    if repeat.sha(BRANCH / w) != repeat.sha(runs / "U03T" / (tag + ".pt")):
        raise ValueError("U04/frozen.pt не равен выбранному снимку")
    inputs = json.loads((runs / "U04/inputs.json").read_bytes())
    pins = {"E-0030/" + k: inputs["sha256"][k] for k in ("policy_impl.py", "route_base.py", "common.py", "run.py")}
    pins.update({"E-0018/policy.py": "7ba3f58990515b438311ffe8f4e29a269bb67523e71633712cd5ffa7adedaa2e",
                 "E-0030/" + w: repeat.sha(BRANCH / w), "E-0030/" + ref: repeat.sha(BRANCH / ref)})
    if not all(repeat.sha(RESULTS / k) == v for k, v in pins.items()):
        raise ValueError("Иные байты, чем при U04")
    out = HERE / "U05"
    out.mkdir()
    repeat.save(out / "started.json", dict(run="U05", utc_epoch=time.time(), selected=tag, dev_sha256=repeat.DEV_SHA))
    try:
        repeat.save(HERE / "U05-pins.json", dict(run="U05", selected=tag, weights=w, reference=ref, sha256=pins))
        repeat.BRANCH["U05"] = "E-0030"
        os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        repeat.replay("U05", out)
    except BaseException as exc:
        repeat.save(out / "failed.json", dict(error=repr(exc)))
        raise


if __name__ == "__main__":
    main()
