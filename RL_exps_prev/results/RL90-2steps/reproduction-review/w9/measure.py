"""New physical development-seven trips. Each process loads policies and input maps only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from backup import DIP, RL
from context import RUN as HERE
from guard import sitecustomize  # Installs the same archive-read exclusion in parent and workers.

for setting in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"
sys.path.insert(0, str(RL/"verify"))
import evaluate as native

ROOT = HERE/"model-root"
LOCAL = ROOT/"results/RL90-2steps"
FRESH = HERE/"new-selection"
DEV_SHA = "4ce3fcd9106332497bf6a6e6ad26040aae303fc297a77dc7606828c5edabe8a6"
MANIFEST_SHA = "03457d02e768d1c2750430108b62128a59ceb1b7e1331906c57a313f62697875"
W4_SHA = "51b7192831575f572dcd726abd1e896213bf10cf9d2e13425c77dcf3c1bf3fb3"


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(path)
    return raw


def sources():
    folder = RL/"development-seven"
    info = json.loads(checked(folder/"manifest.json", MANIFEST_SHA))["banks"]
    paths = {"dev": (DIP/"results/E-0016/data/dev.jsonl", DEV_SHA)}
    for i in range(1,5):
        fname = f"block-{i}.jsonl"
        paths[str(i)] = folder/fname, info[fname]["sha256"]
    return paths


def banks():
    result = {}
    paths = sources()
    for label, (path,h) in paths.items():
        rows = [json.loads(line) for line in checked(path,h).splitlines()]
        if len(rows) != 100 or len({r["geometry"] for r in rows}) != 100:
            raise ValueError(path)
        result[label] = rows
    return result


def start(family):
    global policies
    policies = {}
    for member in (("first","combined") if family=="pair" else (family,)):
        if member=="wave4":
            new_parent = HERE/"parent-registration.json"
            if new_parent.is_file():
                parent = json.loads(new_parent.read_bytes())
                spec = Path(parent["seal"])
                checked(spec,parent["sha256"])
                os.environ["DIPLOM_ROOT"]=parent["root"]
            else:
                spec = RL/"wave4/seal.json"
                checked(spec, W4_SHA)
        else:
            spec = LOCAL/"wave9"/f"candidate-{member}.json"
            os.environ["DIPLOM_ROOT"]=str(ROOT)
        native.setup(spec)
        policies[member] = native.loader, native.weights, sha256(spec.read_bytes()).hexdigest()


def drive(job):
    label, item, bank_sha = job
    level = native.Level.parse("\n".join([item["name"],f'{item["fuel"]} {item["health"]}',*item["grid"]]))
    trips = {}
    for member,(loader, selection, registration) in policies.items():
        env = native.Environment(level, health_period=2)
        c = loader(selection)
        actions = bytearray()
        while env.status is native.Status.RUNNING:
            # Same first maximum and native observation as the registered selection evaluator.
            action = int(c.scores(env.view).argmax())
            actions.append(action)
            env.step(native.MOVES[action])
        trips[member] = dict(candidate=member,registration=registration,bank=label,bank_sha256=bank_sha,
                             id=item["name"], geometry=item["geometry"], outcome=env.status.name,
                             steps=env.steps, refuels=env.refuels, repairs=env.repairs, actions=actions.hex())
    return label, trips


def run(family, workers):
    data = banks()
    members = ("first","combined") if family=="pair" else (family,)
    for member in members:
        (FRESH/member).mkdir(exist_ok=False, parents=True)
    inputs=sources()
    jobs = [(label,row,inputs[label][1]) for label,rows in data.items() for row in rows]
    files = {(m,b):(FRESH/m/(b+".jsonl")).open("x",encoding="utf8",newline="\n") for m in members for b in data}
    try:
        with ProcessPoolExecutor(workers, initializer=start, initargs=(family,)) as pool:
            for i,(label,records) in enumerate(pool.map(drive,jobs),1):
                for member,r in records.items():
                    print(json.dumps(r,separators=(",",":")),file=files[member,label],flush=True)
                if i%25==0:
                    print(family,i,len(jobs),flush=True)
    finally:
        for stream in files.values():
            stream.close()
    for m in members:
        with (FRESH/m/"journal-sha256.json").open("x",encoding="utf8") as receipt:
            json.dump({b:sha256((FRESH/m/(b+".jsonl")).read_bytes()).hexdigest() for b in data},receipt,indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family", choices=("wave4", "first", "combined", "pair"))
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    run(a.family,a.workers)
