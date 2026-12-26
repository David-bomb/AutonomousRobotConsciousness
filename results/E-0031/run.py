"""Registered T00 and E-0018 dev runs. Launch from the lab root."""
import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy_impl import Actor, BlindView, GUARD, HERE, MOVES, R, ROOT, THRESHOLD, WEIGHTS, frozen, initial, sha
from maze.environment import Environment, Status
from maze.levels import Level

RUNS = HERE/"runs"
BANKS = {
    "train": (R/"E-0020/train-extra/train.jsonl", "def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
    "dev": (R/"E-0018/data/dev.jsonl", "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")
}
PHASES = ("PO00", "PO01p", "PO01d", "PO02", "PO03", "PO04", "PO05")
LIMIT = 512*1024**2


def save(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def lines(p):
    return [json.loads(v) for v in p.read_text(encoding="utf-8-sig").splitlines()]


def log(p, v):
    with p.open("a", encoding="utf-8") as file:
        file.write(json.dumps(v, ensure_ascii=False, allow_nan=False)+"\n")


def bank(split):
    p, expected = BANKS[split]
    if sha(p)!=expected:
        raise ValueError(f"{split} digest changed")
    return {r["name"]:r for r in lines(p)}


def partition(rows, count):
    group = defaultdict(list)
    for r in rows.values():
        group[r["family"]].append(r["name"])
    rng = np.random.default_rng(3101)
    result = {"pilot":[], "hold":[], "fit":[]}
    for family in sorted(group):
        names = rng.permutation(sorted(group[family])).tolist()
        result["pilot"].append(names[0])
        result["hold"].extend(names[1:4])
        result["fit"].extend(names[4:4+count])
    return result


def setup(split, weights, single):
    global ROWS, MODELS, HEADS, SINGLE
    torch.set_num_threads(1)
    ROWS, MODELS, HEADS, SINGLE = bank(split), frozen(), initial().eval(), single
    if weights:
        HEADS.load_state_dict(torch.load(weights, weights_only=True,map_location="cpu"))


def env_for(row):
    level = Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))
    return Environment(level)


def getview(env):
    return BlindView.observe(env.view)


def snapshot_digest(env):
    v=getview(env)
    state=(env.level.grid,env.limit,env.health_period,env.steps,env.fuel,env.health,
           env.refuels,env.repairs,env.status.name,v.memory,v.window,v.position,v.dx,v.dy,
           v.fuel_distance,v.repair_distance,v.last_move.name if v.last_move else None,v.moved)
    return hashlib.sha256(json.dumps(state,separators=(",",":")).encode()).hexdigest()


def step(env, move):
    env.step(MOVES[move])
    if not env.moved:
        raise RuntimeError(f"Illegal physical move {move}")


def outcome(env, moves):
    success = int(env.status is Status.SUCCESS)
    return dict(moves=moves, steps=len(moves), terminal_step=env.steps, success=success,
                status=env.status.name, reward=success - .0005*min(len(moves),150))


def branch(env, actor, mode, horizon):
    sim = copy.deepcopy(env)
    commands, chosen = [], []
    while sim.status is Status.RUNNING:
        view = getview(sim)
        if len(commands)>=horizon:
            a = actor.guard(view)[0]
        elif mode=="fixed":
            a = actor.completion(view)[0]
        elif mode=="free":
            a, _, _, picked = actor.choose(view)
            chosen.append(str(int(picked)))
        else:
            raise ValueError(mode)
        step(sim,a)
        commands.append(str(a))
    return dict(**outcome(sim,"".join(commands)), free_choices="".join(chosen))


def collect(task):
    name, split = task
    row = ROWS[name]
    env, actor = env_for(row), Actor(MODELS, HEADS, memo=True)
    commands, states, seen = [], [], set()
    last = -8
    while env.status is Status.RUNNING:
        view = getview(env)
        a = actor.guard(view)[0]
        if len(states)<4 and env.steps-last>=8 and view not in seen:
            b = actor.completion(view)[0]
            if a!=b:
                _, _, x = actor.options(view)
                state = dict(step=env.steps, g=a, c=b, features=x.tolist(), fuel=env.fuel,
                             health=env.health, position=env.position, refuels=env.refuels, repairs=env.repairs,
                             snapshot_sha256=snapshot_digest(env))
                state["one"] = branch(env,actor,"fixed",1)
                state["eight"] = branch(env,actor,"fixed",8)
                states.append(state)
                seen.add(view)
                last = env.steps
        step(env,a)
        commands.append(str(a))
    base = "".join(commands)
    for state in states:
        state["base"] = outcome(env, base[state["step"]:])
    return dict(name=name, family=row["family"], split=split, trajectory=outcome(env,base), states=states)


def diagnose(record):
    env = env_for(ROWS[record["name"]])
    actor = Actor(MODELS, HEADS, memo=True)
    checks = []
    for s in record["states"]:
        prefix = record["trajectory"]["moves"][:s["step"]]
        for letter in prefix[env.steps:]:
            expected = actor.guard(getview(env))[0]
            if int(letter)!=expected:
                raise ValueError("G05 prefix differs")
            step(env, expected)
        if (env.fuel,env.health,list(env.position),env.refuels,env.repairs)!=(s["fuel"],s["health"],s["position"],s["refuels"],s["repairs"]):
            raise ValueError("Restored physical state differs")
        if snapshot_digest(env)!=s["snapshot_sha256"]:
            raise ValueError("Restored physics or observed memory differs")
        view = getview(env)
        a, b, x = actor.options(view)
        if (a,b)!=(s["g"],s["c"]) or not np.array_equal(x,s["features"]):
            raise ValueError("Restored option features differ")
        picked = actor.choose(view)[3]
        committed = s["eight"] if picked else s["base"]
        limited = branch(env,actor,"free",8)
        full = branch(env,actor,"free",float("inf"))
        prefix_len = min(8, len(committed["moves"]), len(limited["moves"]))
        divergence = next((k+1 for k in range(prefix_len) if limited["moves"][k]!=committed["moves"][k]),None)
        checks.append(dict(step=s["step"],picked_c=picked,base=s["base"],committed=committed,
                           limited=limited,full=full,first_divergence=divergence))
    return dict(name=record["name"],family=record["family"],states=checks)


def dev_episode(name):
    row = ROWS[name]
    env = env_for(row)
    actor = Actor(MODELS, HEADS, single=SINGLE)
    actions, base, alternative, selections = [], [], [], []
    while env.status is Status.RUNNING:
        a, g, c, selected = actor.choose(getview(env))
        step(env,a)
        actions.append(str(a))
        base.append(str(g))
        alternative.append(str(c))
        selections.append(str(int(selected)))
    return dict(name=name,family=row["family"],**outcome(env,"".join(actions)),
                g="".join(base), c="".join(alternative), selected="".join(selections))


def available_temperature():
    cmd = ["nvidia-smi","--query-gpu=temperature.gpu","--format=csv,noheader,nounits"]
    return int(subprocess.check_output(cmd,text=True,timeout=10).splitlines()[0])


def cool(out):
    temp = available_temperature()
    if temp >=85:
        log(out/"thermal.jsonl",dict(hot=temp,when=time.time()))
        while temp>=80:
            time.sleep(10)
            temp=available_temperature()
    return temp


def fit(records, pilot, out):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1., LIMIT/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()
    heads = initial().cuda()
    rows = [r for r in records if r["split"] in ("pilot","fit") and r["states"]]
    if not rows:
        raise ValueError("No training disagreements")
    flat = [s for row in rows for s in row["states"]]
    x = torch.tensor([s["features"] for s in flat],dtype=torch.float32,device="cuda")
    y = torch.tensor([s["eight"]["reward"]-s["base"]["reward"] for s in flat],device="cuda")
    offsets = np.cumsum([0]+[len(r["states"]) for r in rows])
    check = []
    for i, head in enumerate(heads):
        rng = np.random.default_rng(3111+i)
        boot = rng.integers(len(rows),size=len(rows))
        opt = torch.optim.Adam(head.parameters(), lr=.003)
        start = torch.nn.utils.parameters_to_vector(head.parameters()).detach().clone()
        with torch.no_grad():
            before = head(x).flatten()
        for update in range(1,13 if pilot else 121):
            maps = rng.choice(boot,size=64)
            indices = rng.integers(offsets[maps],offsets[maps+1])
            idx = torch.tensor(indices,device="cuda")
            pred = head(x[idx]).flatten()
            loss = (pred-y[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if update in (1,12,120):
                with torch.no_grad():
                    after = head(x).flatten()
                    # Two proposed physical actions have logits 0 and value-threshold.
                    d = ((after-THRESHOLD).sigmoid()-(before-THRESHOLD).sigmoid()).abs()
                    delta = torch.nn.utils.parameters_to_vector(head.parameters())-start
                    diagnostic = dict(head=i,update=update,loss=loss.item(),weights_delta=delta.norm().item(),
                                      probability_delta=d.max().item(),changed=int((d>1.e-7).sum()),
                                      decisions_changed=int(((after>THRESHOLD)!=(before>THRESHOLD)).sum()))
                log(out/"updates.jsonl",diagnostic)
                check.append(diagnostic)
    reserved=torch.cuda.max_memory_reserved()
    if reserved>LIMIT or not any(r["changed"] and r["weights_delta"] for r in check):
        raise RuntimeError("CUDA memory or effect check failed")
    torch.save(heads.cpu().eval().state_dict(),out/"final.pt")
    return dict(device=torch.cuda.get_device_name(),reserved=reserved,states=len(flat),maps=len(rows))


def run(phase):
    out = RUNS/phase
    out.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    try:
        temp = cool(out)
        split = "dev" if phase in ("PO00","PO03","PO04") else "train"
        data = bank(split)
        weights = RUNS/"PO02/final.pt" if phase in ("PO03","PO04","PO05") else None
        code = read(HERE/"source-lock.json")
        if any(sha(ROOT/name)!=value for name,value in code.items()):
            raise ValueError("Source lock changed")
        save(out/"manifest.json",dict(phase=phase,bank=BANKS[split][1],source=code,workers=2,
             weights=sha(weights) if weights else None,frozen={k:v[1] for k,v in WEIGHTS.items()},
             torch=str(torch.__version__),cpu=os.cpu_count(),temperature=temp,time=time.time()))
        metrics = {}
        if phase=="PO02":
            metrics=fit(lines(RUNS/"PO01d/episodes.jsonl"),False,out)
        else:
            if phase in ("PO01p","PO01d"):
                pilot_seconds=0 if phase=="PO01p" else read(RUNS/"PO01p/summary.json")["seconds"]
                count=12 if pilot_seconds<=120 else 6 if pilot_seconds<=240 else 3
                groups=partition(data,count)
                labels=("pilot",) if phase=="PO01p" else ("fit","hold")
                tasks=[(name,label) for label in labels for name in groups[label]]
                func=collect
            elif phase=="PO05":
                tasks=[r for r in lines(RUNS/"PO01d/episodes.jsonl") if r["split"]=="hold"]
                func=diagnose
            else:
                tasks=list(data)
                func=dev_episode
            save(out/"plan.json",[t if not isinstance(t,dict) else t["name"] for t in tasks])
            records=[]
            budget={"PO01p":360, "PO01d":1800}.get(phase)
            pool_start=time.monotonic()
            with multiprocessing.get_context("spawn").Pool(2,initializer=setup,initargs=(split,weights,phase=="PO04")) as pool:
                pending=pool.imap(func,tasks,chunksize=1)
                for _ in tasks:
                    timeout=None if budget is None else max(.001,start+budget-time.monotonic())
                    item=pending.next(timeout)
                    records.append(item)
                    log(out/"episodes.jsonl",item)
            metrics["worker_seconds"]=time.monotonic()-pool_start
            metrics["maps"]=len(records)
            if split=="dev":
                metrics["success"]=sum(r["success"] for r in records)
                metrics["terminal"]=dict(Counter(r["status"] for r in records))
                if phase=="PO00":
                    hist=GUARD.parent/"runs/G05-u12-dev.jsonl"
                    if sha(hist)!="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44":
                        raise ValueError("Historical G05 trace changed")
                    ref={r["name"]:r for r in lines(hist)}
                    metrics["exact"]=sum(all(ref[r["name"]][k]==r[k] for k in ("status","moves","steps")) for r in records)
                    if len(records)!=100 or metrics["exact"]!=100:
                        raise ValueError("Zero heads and G05 differ")
                    torch.save(initial().state_dict(),out/"initial.pt")
            else:
                metrics["states"]=sum(len(r["states"]) for r in records)
                if phase=="PO01p":
                    metrics["cuda"]=fit(records,True,out)
        metrics.update(seconds=time.monotonic()-start,temperature_end=cool(out),
                       artifacts={p.name:sha(p) for p in out.iterdir()})
        save(out/"summary.json",metrics)
        print(phase,metrics.get("success",metrics.get("states")),round(metrics["seconds"],1),flush=True)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("phase",choices=PHASES)
    run(args.parse_args().phase)
