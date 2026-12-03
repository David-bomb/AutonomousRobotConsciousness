"""Apply the predeclared development rule and bind the decision and inference files."""
from hashlib import sha256
import json
import os
from pathlib import Path
from prepare_wave3 import HERE, ROOT, DIP, digest, put, encode


def rows(path):
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(records) == len({r["geometry"] for r in records}) == 100
    return records


def main():
    plan = json.loads((HERE / "wave4-plan.json").read_bytes())
    study = HERE / "fuelreturn"
    freeze = json.loads((study / "freeze.json").read_bytes())
    assert digest(study / "freeze.json") == plan["freeze_sha256"]
    assert digest(study / "weights.json") == plan["weights_sha256"]
    totals = {}
    for split in ["dev", "A", "B"]:
        totals[split] = sum(r["results"][3]["outcome"] == "SUCCESS" for r in rows(study/f"reported-{split}.jsonl"))
    for split in ["C", "D"]:
        totals[split] = sum(r["outcome"] == "SUCCESS" for r in rows(HERE/"wave4-training"/f"{split}.jsonl"))
    promoted = totals["dev"] >= 85 and totals["A"] + totals["B"] >= 160 and totals["C"] + totals["D"] > 163
    decision = dict(freeze=plan["freeze_sha256"], plan=digest(HERE/"wave4-plan.json"), totals=totals, promoted=promoted)
    put(HERE/"wave4-decision.json", encode(decision))
    print(decision, flush=True)
    if not promoted:
        return
    directory = HERE/"wave4"
    files = {"rl90_wave4.py": digest(directory/"rl90_wave4.py"), "../fuelreturn/freeze.json": plan["freeze_sha256"]}
    for name, h in freeze["policy_files"].items():
        assert digest(study/name) == h, name
        files["../fuelreturn/"+name] = h
    for name, h in freeze["dependency_files"].items():
        # Worker registered its training comparison script as well as its inference modules.
        # The inference entry imports runtime.early_score and never imports survey/search.py.
        if name == "survey/search.py":
            continue
        assert digest(HERE/name) == h, name
        files["../"+name] = h
    for name in ["departure/train-reserve-weights.json"]:
        files["../"+name] = digest(HERE/name)
    old = json.loads((HERE/"wave1/seal.json").read_bytes())
    files.update({k:v for k,v in old["files"].items() if k.startswith("../../")})
    for name, record in json.loads((HERE/"wave1-runtime.json").read_bytes())["files"].items():
        if not name.startswith("results/RL90-2steps/"):
            files[os.path.relpath(ROOT/name,DIP/"wave4").replace("\\","/")] = record["sha256"]
    extra = dict(old["extra_train"])
    training = ROOT/"results/E-0016/sequence/spatial/large.jsonl"
    extra[os.path.relpath(training,DIP/"wave4").replace("\\","/")] = sha256(training.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    put(directory/"seal.json", encode(dict(entry="rl90_wave4",weights="../fuelreturn/weights.json",
        pythonpath=[".","../fuelreturn"],files=files,extra_train=extra)))
    print(digest(directory/"seal.json"),flush=True)


if __name__ == "__main__":
    main()
