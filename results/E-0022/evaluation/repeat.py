"""Независимые зарегистрированные повторы для E-0021, E-0022 и E-0023, только dev."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

RESULTS=Path(__file__).resolve().parents[2]
ROOT=RESULTS.parent
OLD=RESULTS/"E-0018"
DEV=OLD/"data/dev.jsonl"
DEV_SHA="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
BRANCH={"Q03":"E-0022","H04":"E-0021/barriers","G04":"E-0021/conditional",
        "F04":"E-0021/frontier","S04":"E-0023"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,data):
    with path.open("x",encoding="utf-8") as file:
        json.dump(data,file,ensure_ascii=False,indent=2)
        file.write("\n")


def outdir(run):
    return RESULTS/BRANCH[run].split("/")[0]/"evaluation"


def sample(p,u):
    import numpy as np
    probs=np.asarray(p,dtype=np.float64)
    if probs.shape!=(8,) or not np.isfinite(probs).all() or (probs<0).any() or abs(probs.sum()-1)>1e-6:
        raise ValueError("Invalid physical distribution")
    total=0.
    mass=probs.sum()
    for i,prob in enumerate(probs):
        total+=float(prob/mass)
        if total>u:
            return i
    return int(np.flatnonzero(probs)[-1])


def replay(run,out):
    s=json.loads((out.parent/(run+"-pins.json")).read_bytes())
    branch=RESULTS/BRANCH[run]
    weights=branch/s["weights"]
    reference=branch/s["reference"]
    # Paths in the hand-checked intake refer to code, weights and historical traces only.
    for rel,h in s["sha256"].items():
        path=RESULTS/rel
        if not (path.resolve().is_relative_to(RESULTS.resolve()) and
                (path.suffix in {".py",".dll",".cpp",".pt",".md"} or path==reference)):
            raise ValueError(f"Unexpected intake {rel}")
        if sha(path)!=h:
            raise ValueError(f"Digest changed: {rel}")
    assert weights.relative_to(RESULTS).as_posix() in s["sha256"]
    assert (branch/"policy_impl.py").relative_to(RESULTS).as_posix() in s["sha256"]
    raw=DEV.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==DEV_SHA
    cases=[json.loads(line) for line in raw.splitlines()]
    ref=[json.loads(line) for line in reference.read_bytes().splitlines()]
    if s.get("seed_field"):
        ref=[r for r in ref if r[s["seed_field"]]==230301]
    expected={r["name"]:r for r in ref}
    assert len(ref)==len(cases)==len(expected)==100 and set(expected)=={r["name"] for r in cases}
    assert sorted(Counter(r["family"] for r in cases).values())==[10]*10
    import numpy as np
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sys.path[:0]=[str(OLD),str(ROOT),str(branch)]
    from maze.levels import Level
    from maze.environment import Environment, Status
    from maze.interface import Move
    from policy import BlindView
    from policy_impl import load_policy
    if run=="S04":
        from policy_impl import load_distribution
    order=tuple(Move)
    metadata={"run":run,"registration":s,"dev_sha256":DEV_SHA,"python":sys.version,"torch":str(torch.__version__),
              "device":"cpu","threads":1,"physical_order":[m.name for m in order],
              "evaluator_sha256":sha(Path(__file__)),"reference_sha256":sha(reference),
              "physics":{p:sha(ROOT/"maze"/(p+".py")) for p in ("levels","interface","environment","memory","grid")}}
    save(out/"inputs.json",metadata)
    counts=Counter({r["family"]:0 for r in cases})
    differences=[]
    distribution_checks=0
    with (out/"outcomes.jsonl").open("x",encoding="utf-8") as file, torch.inference_mode():
        for case in cases:
            level=Level.parse("\n".join([case["name"],f'{case["fuel"]} {case["health"]}',*case["grid"]]))
            env=Environment(level)
            act=load_policy(weights)
            if run=="S04":
                dist=load_distribution(weights)
                generator=np.random.Generator(np.random.PCG64(230301))
                seen={}
                repeated_checks=0
                prob_stream=hashlib.sha256()
                draw_stream=hashlib.sha256()
            commands=[]
            while env.status is Status.RUNNING:
                view=BlindView.observe(env.view)
                move=act(view)
                if type(move) is not Move:
                    raise ValueError("Unexpected action")
                index=order.index(move)
                if run=="S04":
                    probabilities=np.asarray(dist.probabilities(view),dtype=np.float64)
                    pbytes=probabilities.astype("<f8").tobytes()
                    same_view=view in seen
                    assert seen.setdefault(view,pbytes)==pbytes
                    if not commands or (same_view and repeated_checks<3):
                        fresh=np.asarray(load_distribution(weights).probabilities(view),dtype=np.float64)
                        np.testing.assert_array_equal(fresh,probabilities)
                        repeated_checks+=int(same_view)
                    u=generator.random()
                    assert sample(probabilities,u)==index, "External sampler mismatch"
                    prob_stream.update(pbytes)
                    draw_stream.update(np.float64(u).astype("<f8").tobytes())
                    distribution_checks+=1
                commands.append(str(index))
                env.step(move)
            row={"name":case["name"],"family":case["family"],"status":env.status.name,
                 "success":int(env.status is Status.SUCCESS),"steps":env.steps,
                 "refuels":env.refuels,"repairs":env.repairs,"moves":"".join(commands)}
            original=expected[row["name"]]
            assert {"status","steps","moves"}<=original.keys()
            if run=="S04":
                row.update(seed=230301,draws=env.steps,distributions_sha256=prob_stream.hexdigest(),
                           u_sha256=draw_stream.hexdigest(),fresh_on_repeat=repeated_checks)
            diff=[k for k in row if k in original and row[k]!=original[k]]
            if diff:
                differences.append({"name":row["name"],"fields":diff})
            counts[row["family"]]+=row["success"]
            file.write(json.dumps(row)+"\n")
            file.flush()
    assert all(sha(RESULTS/p)==h for p,h in s["sha256"].items())
    result={"run":run,"maps":100,"score":sum(counts.values()),"matches":100-len(differences),"differences":differences,
            "by_family":counts,"distribution_action_checks":distribution_checks,"outcomes_sha256":sha(out/"outcomes.jsonl")}
    save(out/"result.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",choices=BRANCH)
    run=parser.parse_args().run
    out=outdir(run)/run
    out.mkdir(exist_ok=False)
    save(out/"started.json",{"utc_epoch":time.time(),"run":run})
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    try:
        replay(run,out)
    except BaseException as e:
        save(out/"failed.json",{"exception":repr(e)})
        raise
