"""Зарегистрированные C04/N04/B03/J03/E20-P04. Единственный банк поездок — E-0018 dev."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
ROOT = EXP.parents[1]
OLD = ROOT / "results/E-0018"
DEV = OLD / "data/dev.jsonl"
DEV_SHA = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
BRANCH = {"C04":"completion","N04":"inpaint","B03":"belief","J03":"vision","E20-P04":"posterior"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def inputs(run):
    b = EXP/BRANCH[run]
    r = b/"runs"
    if run == "C04":
        s = read(r/"selected.json")
        meta = read(r/"C02-started.json")
        return r/"frozen.pt",r/(s["tag"]+"-dev.jsonl"),{
            b/"policy_impl.py":s["policy_sha256"],r/"frozen.pt":s["weights_sha256"], b/"run.py":meta["code"]}
    if run == "N04":
        s = read(r/"N03/selected.json")
        m = read(b/"manifest.json")
        files = ["policy_impl.py","../itinerary/policy_impl.py","../../E-0018/policy.py","runs/N03/frozen.pt"]
        pins = {(b/f).resolve():m[f] for f in files}
        assert pins[r/"N03/frozen.pt"] == s["weights"]
        return r/"N03/frozen.pt",r/"N03"/f'rl-{s["step"]:02}.jsonl',pins
    if run == "B03":
        scores = rows(r/"B02/scores.jsonl")
        tag = max(scores,key=lambda a:(a["success"],-a["successful_steps"]))["tag"]
        pins = {ROOT/k:v for k,v in rows(r/"B02/meta.jsonl")[0]["code"].items()}
        pins[r/"B02/frozen.pt"] = "1d541d845381caabaf0b041bbeb15f6df9ffa5d960aeabceb7dc3afac4ea6f04"
        return r/"B02/frozen.pt",r/"B02"/(tag+".jsonl"),pins
    if run == "J03":
        r = r/"J02"
        assert (r/"summary.json").is_file()
        s = read(r/"selected.json")
        pins = {ROOT/k:v for k,v in read(r/"manifest.json")["sources"].items()}
        pins[r/"frozen.pt"] = s["weights_sha256"]
        return r/"frozen.pt",r/(s["tag"]+".jsonl"),pins
    s = read(r/"E20-P02/summary.json")
    step = s["selected"]
    assert step in (8,16,24)
    weights = r/"E20-P01"/f"u{step}.pt"
    pins = {ROOT/k:v for k,v in read(r/"E20-P02/input.json")["code"].items()}
    pins[weights] = s["results"][str(step)]["weights"]
    return weights,r/"E20-P02"/f"u{step}.jsonl",pins


def run_episode_set(run, dest):
    branch = EXP/BRANCH[run]
    weights, source, pins = inputs(run)
    # Metadata cannot direct this process into another dataset.
    safe = {OLD/"policy.py", *[(ROOT/"maze")/(n+".py") for n in ("interface","levels","grid","environment","memory")],
            *(EXP/"itinerary"/n for n in ("policy_impl.py","train.py")),
            EXP/"spatial/runs/E20-S01/u4.pt", *(EXP/"spatial"/n for n in ("policy_impl.py","spatial.cpp","spatial.dll","pilot.py")),
            EXP/"itinerary/runs/I02/frozen.pt", weights}
    for path, digest in pins.items():
        assert path in safe or (path.parent == branch and path.suffix in {".py",".md",".cpp",".dll"}), path
        assert sha(path) == digest.lower(), path
    assert sha(OLD/"policy.py")=="7ba3f58990515b438311ffe8f4e29a269bb67523e71633712cd5ffa7adedaa2e"
    data = DEV.read_bytes()
    assert hashlib.sha256(data).hexdigest()==DEV_SHA
    cases = [json.loads(line) for line in data.splitlines()]
    ref = rows(source)
    assert len(ref)==len(cases)==len({r["name"] for r in cases})==100
    assert [r["name"] for r in cases]==[r["name"] for r in ref]
    assert sorted(Counter(r["family"] for r in cases).values()) == [10]*10
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sys.path[:0] = [str(OLD), str(ROOT), str(branch)]
    from maze.levels import Level
    from maze.interface import Move
    from maze.environment import Environment, Status
    from policy import BlindView
    from policy_impl import load_policy
    paths = sorted(set(pins) | {weights,source,OLD/"policy.py",Path(__file__)} |
                   {ROOT/"maze"/(n+".py") for n in ("interface","levels","grid","environment","memory")})
    manifest = {"run":run,"python":sys.version,"torch":str(torch.__version__),"device":"cpu","threads":1,
                "weights":str(weights),"reference":str(source),"dev_sha256":DEV_SHA,
                "sha256":{str(p.relative_to(ROOT)):sha(p) for p in paths}}
    if run == "B03":
        selected = source.with_suffix(".pt")
        a,b = [torch.load(p,map_location="cpu",weights_only=True) for p in (weights,selected)]
        assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
        manifest["equal_tensors_to_selected"] = list(a)
        manifest["selected_sha256"] = sha(selected)
    save(dest/"inputs.json",manifest)
    differences = []
    counts = Counter({r["family"]:0 for r in cases})
    with (dest/"outcomes.jsonl").open("x",encoding="utf-8") as file, torch.inference_mode():
        for case, original in zip(cases,ref,strict=True):
            level = Level.parse("\n".join([case["name"],f'{case["fuel"]} {case["health"]}',*case["grid"]]))
            env = Environment(level)
            decide = load_policy(weights)
            commands = []
            while env.status is Status.RUNNING:
                action = decide(BlindView.observe(env.view))
                assert type(action) is Move
                env.step(action)
                commands.append(str(tuple(Move).index(action)))
            row = {"name":level.title,"family":case["family"],"status":env.status.name,
                   "success":int(env.status is Status.SUCCESS),"steps":env.steps,
                   "refuels":env.refuels,"repairs":env.repairs,"moves":"".join(commands)}
            file.write(json.dumps(row)+"\n")
            file.flush()
            counts[row["family"]] += row["success"]
            diff = [k for k in row if k in original and row[k]!=original[k]]
            if diff:
                differences.append({"name":level.title,"fields":diff})
    assert all(sha(p)==manifest["sha256"][str(p.relative_to(ROOT))] for p in paths)
    result = {"run":run,"maps":100,"matches":100-len(differences),"differences":differences,
              "score":sum(counts.values()),"by_family":counts,"outcomes_sha256":sha(dest/"outcomes.jsonl")}
    save(dest/"result.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run",choices=BRANCH)
    name = parser.parse_args().run
    dest = HERE/name
    dest.mkdir(exist_ok=False)
    save(dest/"started.json",{"run":name,"utc_epoch":time.time()})
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    try:
        run_episode_set(name,dest)
    except BaseException as error:
        save(dest/"failed.json",{"error":repr(error),"utc_epoch":time.time()})
        raise
