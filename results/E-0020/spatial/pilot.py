"""Registered train/dev pilot for E20-S00..S03. Run from the Research Lab root."""
import argparse
import hashlib
import json
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from policy_impl import Actor, Frozen, HERE, MOVES, ROOT, features

E18 = ROOT / "results/E-0018"
sys.path.insert(0, str(E18))
from policy import BlindView
from maze.environment import Environment, Status
from maze.levels import Level

RUNS = HERE / "runs"
HASH = {"train": "e219d33909baff8134ad24dd7023ff5c9e851e8911ed26eef3fed9782b05ee65",
        "dev": "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def append(path, data):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n")


def bank(split):
    expected = HASH[split]
    path = E18 / "data" / (split+".jsonl")
    if digest(path) != expected:
        raise RuntimeError(f"Hash mismatch for {split}")
    cases = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        level = Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))
        cases.append((row["family"], level))
    return cases


def row_for(family, env, commands, service_events):
    return dict(name=env.level.title, family=family, status=env.status.name,
                success=int(env.status is Status.SUCCESS), steps=env.steps,
                refuels=env.refuels, repairs=env.repairs, service_events=service_events,
                moves="".join(map(str,commands)))


def step_record(env, move, events):
    before = (env.refuels, env.repairs)
    env.step(move)
    for sym, old, new in zip("FR", before, (env.refuels,env.repairs)):
        if new > old:
            events.append((env.steps,sym))
    return int(env.refuels > 0 and before[0] == 0) + int(env.repairs > 0 and before[1] == 0)


def dev_trip(case, net, proof):
    family, level = case
    env, actor = Environment(level), Frozen(net, proof)
    cmds, events = [], []
    evidence = np.zeros((2,3), dtype=np.int64)
    while env.status is Status.RUNNING:
        observation = BlindView.observe(env.view)
        xs = features(observation, actor.proof)
        served = np.array([env.refuels, env.repairs]) > 0
        detected = xs[0][1:,7] > 0
        evidence += np.stack((served, detected & served, detected & ~served),axis=1)
        move = actor.choose_features(xs)
        cmds.append(MOVES.index(move))
        step_record(env, move, events)
    row = row_for(family,env,cmds,events)
    row["service_evidence"] = evidence.tolist()
    return row


def eval_dev(dest, cases, net, proof=True):
    results = []
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(lambda case: dev_trip(case, net, proof), cases):
            append(dest, row)
            results.append(row)
    tally = dict(Counter(r["status"] for r in results))
    families = {f:sum(r["success"] for r in results if r["family"]==f) for f,_ in cases}
    print(dest.name, tally, round(time.monotonic()-start,1), flush=True)
    return dict(n=len(cases), success=sum(families.values()), families=families, status=tally,
                evidence=np.sum([r["service_evidence"] for r in results],axis=0).tolist())


def episode_batch(cases, net, pool, seed, dest, update):
    device = next(net.parameters()).device
    envs = [Environment(level) for _,level in cases]
    active = list(range(len(envs)))
    histories = [[] for _ in envs]
    commands = [[] for _ in envs]
    events = [[] for _ in envs]
    rng = np.random.default_rng(seed)
    while active:
        views = [BlindView.observe(envs[i].view) for i in active]
        xs = list(pool.map(features,views))
        t, a, mask = [torch.as_tensor(np.stack(v), device=device) for v in zip(*xs)]
        with torch.no_grad():
            logp = net(t,a,mask).log_softmax(-1).cpu().numpy()
        still_running = []
        for j,i in enumerate(active):
            probs = np.exp(logp[j].astype(np.float64))
            action = int(rng.choice(8, p=probs/probs.sum()))
            env = envs[i]
            old_dist = max(abs(env.view.dx),abs(env.view.dy))
            new_service = step_record(env, MOVES[action], events[i])
            commands[i].append(action)
            reward = -0.003 + .015*(old_dist-max(abs(env.view.dx),abs(env.view.dy))) + .25*new_service
            if env.status is Status.RUNNING:
                still_running.append(i)
            else:
                reward += 4 if env.status is Status.SUCCESS else -1
                result = row_for(cases[i][0],env,commands[i],events[i])
                append(dest,dict(update=update, **result))
            histories[i].append((*xs[j], action, logp[j,action], reward))
        active = still_running
    transitions = []
    for hist in histories:
        ret = 0.
        for *sample,reward in reversed(hist):
            ret = reward + .99*ret
            transitions.append((*sample,ret))
    return [torch.as_tensor(np.stack(v), device=device) for v in zip(*transitions)]


def fit(out, cases):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for E20-S01")
    net = Actor().cuda()
    net.load_state_dict(torch.load(RUNS/"E20-S00"/"initial.pt", weights_only=True))
    optimizer = torch.optim.Adam(net.parameters(),lr=.003)
    rng = np.random.default_rng(203852)
    families = defaultdict(list)
    for c in cases:
        families[c[0]].append(c)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for update in range(1,9):
            batch = [group[i] for family,group in sorted(families.items())
                     for i in rng.choice(len(group),2,replace=False)]
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            t,a,mask,act,old,ret = episode_batch(batch,net,pool,int(rng.integers(2**32)),
                                                 out/"train.jsonl",update)
            adv = ((ret-ret.mean())/(ret.std(unbiased=False)+1e-8)).float()
            initial = [p.detach().clone() for p in net.parameters()]
            with torch.no_grad():
                logits_before = net(t,a,mask)
            losses, grads = [], []
            for epoch in range(3):
                for idx in torch.randperm(len(t),device=t.device).split(512):
                    scores = net(t[idx],a[idx],mask[idx])
                    chosen = scores.log_softmax(-1).gather(1,act[idx,None]).squeeze(1)
                    ratio = torch.exp(chosen-old[idx])
                    loss = -torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    grads.append(float(torch.nn.utils.clip_grad_norm_(net.parameters(),1).item()))
                    optimizer.step()
                    losses.append(loss.item())
            with torch.no_grad():
                after = net(t,a,mask)
                delta = sum((p-q).square().sum() for p,q in zip(net.parameters(),initial)).sqrt().item()
                change = ((after.argmax(-1)!=logits_before.argmax(-1))).sum().item()
            report = dict(update=update,cuda=torch.cuda.get_device_name(),device=str(t.device),steps=len(t),
                          return_mean=ret.mean().item(),loss=float(np.mean(losses)),grad_max=max(grads),
                          parameter_delta_l2=delta,logit_delta_max=(after-logits_before).abs().max().item(),
                          changed_greedy_samples=change,seconds=time.monotonic()-start,
                          peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
            append(out/"updates.jsonl",report)
            print(report,flush=True)
            if not (delta>0 and report["logit_delta_max"]>0 and report["grad_max"]>0):
                raise RuntimeError("CUDA RL update did not change move logits")
            if report["peak_reserved"]>1024**3:
                raise RuntimeError("GPU memory threshold from director exceeded")
            if update in (4,8):
                path = out/f"u{update}.pt"
                torch.save({k:v.cpu() for k,v in net.state_dict().items()},path)
                save(out/f"u{update}.sha256.json",dict(sha256=digest(path)))


def load_net(path):
    net = Actor()
    net.load_state_dict(torch.load(path, map_location="cpu",weights_only=True))
    return net.eval()


def run(phase):
    out = RUNS/phase
    out.mkdir(parents=True,exist_ok=False)
    paths = [HERE/name for name in ("pilot.py","policy_impl.py","spatial.cpp","spatial.dll","protocol.md")]
    paths += [E18/"policy.py"]+[ROOT/"maze"/(name+".py") for name in ("environment","memory","levels","grid","interface")]
    save(out/"input.json",dict(code={str(p.relative_to(ROOT)):digest(p) for p in paths},
                               banks=HASH,seed=203852 if phase=="E20-S01" else 203851,
                               torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,python=sys.version))
    try:
        torch.set_num_threads(1)
        torch.manual_seed(203852 if phase=="E20-S01" else 203851)
        if phase=="E20-S00":
            path = out/"initial.pt"
            torch.save(Actor().state_dict(),path)
            report = eval_dev(out/"dev.jsonl",bank("dev"),load_net(path))
            save(out/"summary.json",dict(weights=digest(path),**report))
        elif phase=="E20-S01":
            fit(out,bank("train"))
            save(out/"summary.json",dict(updates=8))
        elif phase=="E20-S02":
            cases = bank("dev")
            reports = {}
            for upd in (4,8):
                path = RUNS/"E20-S01"/f"u{upd}.pt"
                reports[upd] = dict(weights=digest(path),
                                    **eval_dev(out/f"u{upd}.jsonl",cases,load_net(path)))
            selected = max(reports,key=lambda u: reports[u]["success"])
            save(out/"summary.json",dict(selected=selected,results=reports))
        else:
            upd = json.loads((RUNS/"E20-S02"/"summary.json").read_text())["selected"]
            path = RUNS/"E20-S01"/f"u{upd}.pt"
            report = eval_dev(out/"dev.jsonl",bank("dev"),load_net(path),False)
            save(out/"summary.json",dict(selected=upd,weights=digest(path),**report))
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["E20-S00","E20-S01","E20-S02","E20-S03"])
    args = parser.parse_args()
    run(args.phase)
