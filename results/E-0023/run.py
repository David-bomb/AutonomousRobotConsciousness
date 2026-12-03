"""E-0023 registered train/dev runs with externally reset, map-blind random streams."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import torch
from policy_impl import (BASE, BASE_SHA, HERE, ROOT, MOVES, OFFSETS, BlindView, Distribution, Encoder,
                         ExternalSampler, Network, PRIMARY_SEED, batch_inputs, normalize)
from maze.environment import Environment, Status
from maze.levels import Level

RUNS = HERE / "runs"
SEEDS = (PRIMARY_SEED, 230302, 230303, 230304)
DATA = {"train": (ROOT / "results/E-0020/train-extra/train.jsonl", "def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
        "dev": (ROOT / "results/E-0018/data/dev.jsonl", "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
LIMIT = int(.6 * 1024**3)
PHASES = ("S00", "S01", "S02P", "S02T", "S03-08", "S03-16", "S03-24")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def log(out, name, data):
    with (out / name).open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, allow_nan=False)+"\n")


def bank(split):
    path, expected = DATA[split]
    if sha(path) != expected:
        raise ValueError(f"{split} hash mismatch")
    return [json.loads(v) for v in path.read_text(encoding="utf-8-sig").splitlines()]


def environment(row):
    return Environment(Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]])))


def init_net():
    if sha(BASE) != BASE_SHA:
        raise ValueError("I02 initial weight mismatch")
    torch.manual_seed(230305)
    net = Network()
    net.base.load_state_dict(torch.load(BASE, map_location="cpu", weights_only=True))
    return net.eval()


def terminal_cycle(moves):
    for period in range(2, 17):
        if len(moves) < 3*period:
            break
        tail = moves[-period:]
        if moves[-3*period:] == tail*3 and np.all(OFFSETS[[int(k) for k in tail]].sum(axis=0) == 0):
            return period
    return None


def complete(row, env, moves, seed, deviations, probabilities):
    success = int(env.status is Status.SUCCESS)
    return dict(name=row["name"], family=row["family"], status=env.status.name,
                success=success, steps=env.steps, refuels=env.refuels, repairs=env.repairs,
                seed=seed, moves=moves, terminal_cycle=terminal_cycle(moves) if not success else None,
                deviations=deviations, distributions_sha256=probabilities.hexdigest(),
                reward=success - .001*min(env.steps,150))


def summarize(rows):
    return dict(n=len(rows), successes=sum(r["success"] for r in rows),
                successful_steps=sum(r["steps"] for r in rows if r["success"]),
                total_steps=sum(r["steps"] for r in rows),
                terminal_cycles=sum(r["terminal_cycle"] is not None for r in rows),
                reasons=dict(Counter(r["status"] for r in rows)),
                families={f:sum(r["success"] for r in rows if r["family"]==f)
                          for f in sorted({r["family"] for r in rows})})


def setup_dev(path):
    global DEV_NET
    torch.set_num_threads(1)
    DEV_NET = Network()
    DEV_NET.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    DEV_NET.eval()


def dev_episode(job):
    row, seed = job
    env = environment(row)
    dist = Distribution(DEV_NET)
    sampler = ExternalSampler(seed) if seed is not None else None
    moves, deviations, history = [], 0, hashlib.sha256()
    while env.status is Status.RUNNING:
        obs = BlindView.observe(env.view)
        p = dist.probabilities(obs)
        best = dist.encoder.encode(obs)[3]
        if np.argmax(p) != best or np.min(p) < 0:
            raise RuntimeError("Distribution invariant violated")
        history.update(np.asarray(p, dtype="<f8").tobytes())
        a = sampler.sample(p) if sampler else int(best)
        env.step(MOVES[a])
        if not env.moved:
            raise RuntimeError("A forbidden move was selected")
        moves.append(str(a))
        deviations += int(a != best)
    return complete(row,env,"".join(moves),seed,deviations,history)


def dev(out, phase, weights, workers):
    cases = bank("dev")
    seeds = [None] if phase == "S00" else SEEDS
    results = defaultdict(list)
    jobs = [(case, seed) for case in cases for seed in seeds]
    with ProcessPoolExecutor(workers, initializer=setup_dev, initargs=(weights,)) as pool:
        for result in pool.map(dev_episode, jobs):
            results[result["seed"]].append(result)
            log(out,"episodes.jsonl",result)
    scores = {str(seed):summarize(rows) for seed,rows in results.items()}
    if phase == "S00":
        prior = ROOT / "results/E-0020/itinerary/runs/I02/rl-08.jsonl"
        saved = {r["name"]:r for v in prior.read_text().splitlines() if (r:=json.loads(v))}
        exact = sum(all(saved[r["name"]][k]==r[k] for k in ("status","moves","steps")) for r in results[None])
        save(out/"identity.json",dict(exact=exact,n=len(cases),reference_sha256=sha(prior)))
        if exact != len(cases):
            raise RuntimeError("Deterministic trajectories differ from I02")
    return dict(seeds=scores, mean_successes=float(np.mean([s["successes"] for s in scores.values()])))


def train_batch(rows, seeds, net):
    envs = [environment(row) for row in rows]
    encoders = [Encoder(deepcopy(net.base).cpu()) for _ in rows]
    samplers = [ExternalSampler(seed) for seed in seeds]
    traces, buffers = [[] for _ in rows], [[] for _ in rows]
    hashes = [hashlib.sha256() for _ in rows]
    deviations = [0]*len(rows)
    while True:
        active = [i for i,env in enumerate(envs) if env.status is Status.RUNNING]
        if not active:
            break
        data = [encoders[i].encode(BlindView.observe(envs[i].view)) for i in active]
        with torch.no_grad():
            probs = net(*batch_inputs(data,"cuda")).cpu().numpy()
        for i, inputs, p in zip(active, data, probs):
            p = normalize(p)
            hashes[i].update(np.asarray(p, dtype="<f8").tobytes())
            a = samplers[i].sample(p)
            envs[i].step(MOVES[a])
            if not envs[i].moved:
                raise RuntimeError("Invalid sampled train move")
            traces[i].append(str(a))
            deviations[i] += int(a != inputs[3])
            buffers[i].append((inputs,a))
    outcomes = [complete(row,env,"".join(trace),seed,d,h) for row,env,trace,seed,d,h
                in zip(rows,envs,traces,seeds,deviations,hashes)]
    return outcomes,buffers


def train(out, phase, net):
    pilot = phase == "S02P"
    torch.cuda.set_per_process_memory_fraction(min(1., LIMIT/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()
    net = net.cuda().eval()
    opt = torch.optim.Adam((p for p in net.parameters() if p.requires_grad),lr=.008)
    if not pilot:
        opt.load_state_dict(torch.load(RUNS/"S02P/adam.pt",map_location="cuda",weights_only=True))
    draws = np.random.default_rng(230306 if pilot else 230308)
    streams = np.random.default_rng(230307 if pilot else 230309)
    groups = defaultdict(list)
    for row in bank("train"):
        groups[row["family"]].append(row)
    if len(groups) != 10:
        raise ValueError("Expected 10 T00 families")
    panel = None
    if not pilot:
        with np.load(RUNS/"S02P/panel.npz",allow_pickle=False) as archive:
            panel = [torch.as_tensor(archive[str(i)],device="cuda") for i in range(4)]
    for step in (range(1,2) if pilot else range(2,25)):
        rows = [g[int(draws.integers(len(g)))] for _,g in sorted(groups.items())]
        seeds = [int(s) for s in streams.integers(2**32,size=10,dtype=np.uint64)]
        outcomes,buffers = train_batch(rows,seeds,net)
        if panel is None:
            data = [x for path in buffers for x,_ in path[::max(1,len(path)//12)][:12]]
            panel = batch_inputs(data,"cuda")
            np.savez_compressed(out/"panel.npz", **{str(i):p.cpu().numpy() for i,p in enumerate(panel)})
        with torch.no_grad():
            before = net(*panel).detach()
            old = {n:p.detach().clone() for n,p in net.named_parameters() if p.requires_grad}
        opt.zero_grad(set_to_none=True)
        for row,trajectory in zip(outcomes,buffers):
            log(out,"episodes.jsonl",dict(update=step,**row))
            for idx in range(0,len(trajectory),256):
                data,actions = zip(*trajectory[idx:idx+256])
                p = net(*batch_inputs(data,"cuda"))
                chosen = p.gather(1,torch.tensor(actions,device="cuda")[:,None])
                (-(row["reward"]-.5)*chosen.log().sum()/10.).backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            after = net(*panel)
            delta = (after-before).abs().amax(dim=1)
            pd = {n:float((v-old[n]).abs().max()) for n,v in net.named_parameters() if n in old}
            metric = dict(step=step,train_success=sum(r["success"] for r in outcomes),
                          grad_norm=float(grad), parameter_delta=pd, changed_distributions=int((delta>1.e-7).sum()),
                          max_probability_delta=float(delta.max()), changed_argmax=int((before.argmax(1)!=after.argmax(1)).sum()),
                          panel=len(panel[0]), allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
        log(out,"updates.jsonl",metric)
        print("RL",step,metric["train_success"],metric["max_probability_delta"],flush=True)
        if metric["reserved"] > LIMIT or (step==1 and (not metric["changed_distributions"] or not max(pd.values()))):
            raise RuntimeError("CUDA update or memory limit failed")
        if step in (1,8,16,24):
            torch.save({n:p.detach().cpu() for n,p in net.state_dict().items()},out/f"step-{step:02}.pt")
    if pilot:
        torch.save(opt.state_dict(),out/"adam.pt")
    return dict(device=torch.cuda.get_device_name(),peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated())


def run(phase, workers):
    out = RUNS / phase
    out.mkdir(exist_ok=False,parents=True)
    start = time.time()
    try:
        torch.set_num_threads(1)
        net = init_net()
        weights = BASE
        if phase=="S02T":
            weights = RUNS/"S02P/step-01.pt"
        elif phase.startswith("S03"):
            weights = RUNS/"S02T"/("step-"+phase[-2:]+".pt")
        if weights != BASE:
            net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
        initial = out/"input.pt"
        torch.save(net.state_dict(),initial)
        sources = [Path(__file__),HERE/"policy_impl.py",HERE/"protocol.md",
                   ROOT/"results/E-0020/itinerary/policy_impl.py",ROOT/"results/E-0018/policy.py",
                   *(ROOT/"maze"/s for s in ("environment.py","grid.py","interface.py","memory.py","levels.py"))]
        save(out/"manifest.json",dict(phase=phase,start=start,seed_init=230305,primary_seed=PRIMARY_SEED,seeds=SEEDS,
             map_seed=(230306 if phase=="S02P" else 230308) if phase.startswith("S02") else None,
             external_episode_seed_rng=(230307 if phase=="S02P" else 230309) if phase.startswith("S02") else None,
             torch=str(torch.__version__),numpy=np.__version__,python=sys.version,weights=str(weights),
             weights_sha256=sha(weights),input_sha256=sha(initial),train=DATA["train"][1],dev=DATA["dev"][1],
             sources={str(p.relative_to(ROOT)):sha(p) for p in sources}))
        result = train(out,phase,net) if phase.startswith("S02") else dev(out,phase,initial,workers)
        result["seconds"] = time.time()-start
        result["artifacts"] = {p.name:sha(p) for p in out.iterdir()}
        save(out/"summary.json",result)
        print(phase,result.get("mean_successes",result.get("peak_reserved")),flush=True)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=PHASES)
    parser.add_argument("--workers",type=int,choices=range(1,5),default=2)
    args=parser.parse_args()
    run(args.phase,args.workers)
