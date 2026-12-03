"""T01, R01, D01. Разрешённые банки зашиты вместе с SHA-256."""
import os
for library in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[library] = "1"
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import torch
from ports import (Actor, BlindView, G05, MOVES, OFF, PortNet, ROOT, entry,
                   legal, static_features)
from maze.environment import Environment, Status
from maze.levels import Level

HERE = Path(__file__).resolve().parent
TRAIN = ROOT / "results/E-0020/train-t01/train.jsonl"
DEV = ROOT / "results/E-0018/data/dev.jsonl"
ROUTES = TRAIN.parent / "custodian/routes.jsonl"
BASELINE = G05.with_name("G05-u12-dev.jsonl")
DIGEST = {TRAIN: "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
          DEV: "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
          ROUTES: "c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9",
          BASELINE: "ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44",
          G05: "a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"}
torch.set_num_threads(1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    if sha(path) != DIGEST[path]:
        raise ValueError(f"unapproved content: {path}")
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def environment(row):
    lines = [row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]
    return Environment(Level.parse("\n".join(lines)))


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n")


def save_net(net, filename):
    with (HERE / filename).open("xb") as f:
        torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()}, f)


def load_net(filename, device="cpu"):
    net = PortNet().to(device)
    net.load_state_dict(torch.load(HERE / filename, weights_only=True, map_location=device))
    return net.eval()


def cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., (512 * 1024**2) / total), 0)
    return torch.device("cuda:0")


def episode(case, actor, audit=False):
    env = environment(case)
    # Внешний кеш равных аргументов у чистой функции с неизменными весами.
    # Его ключом служит весь BlindView, а содержимое недоступно выбирающей сети.
    choose = lru_cache(maxsize=256)(lambda v: actor.decision(v, audit))
    actions = []
    cuts = gates = altered = pairdiff = cut_steps = junctions = 0
    while env.status is Status.RUNNING:
        v = BlindView.observe(env.view)
        a, base, ncut, switched, opposite = choose(v)
        cuts += ncut
        cut_steps += ncut > 0
        gates += switched
        altered += base >= 0 and a != base
        pairdiff += a != opposite
        junctions += len(legal(v)) >= 3
        env.step(MOVES[a])
        actions.append(str(a))
    return dict(name=case["name"], family=case["family"], status=env.status.name,
                success=int(env.status is Status.SUCCESS), steps=env.steps,
                moves="".join(actions), refuels=env.refuels, repairs=env.repairs,
                closed_ports=cuts, closed_steps=cut_steps, switches=gates,
                changed_driver=altered, changed_rule_same_view=pairdiff, junctions=junctions)


def prepare():
    device = cuda()
    rng = np.random.default_rng(7410)
    bank = read_rows(TRAIN)
    witnesses = {r["name"]:r["path"] for r in read_rows(ROUTES)}
    torch.manual_seed(7411)
    net = PortNet().to(device)
    save_net(net, "T01-initial.pt")
    features, rows, masks, labels = [], [], [], []
    for i in rng.permutation(len(bank))[:256]:
        row = bank[i]
        env = environment(row)
        path = witnesses[row["name"]]
        moves = []
        omitted = 0
        for p,q in zip(path, path[1:]):
            assert env.position == tuple(p) and env.status is Status.RUNNING
            v = BlindView.observe(env.view)
            a = OFF.index((q[0]-p[0], q[1]-p[1]))
            ports = legal(v)
            source = entry(v)
            assert a in ports
            if len(ports) > 1 and a == source:
                omitted += 1
            else:
                features.append(static_features(v))
                rows.append(source)
                masks.append([j in ports and (j != source or len(ports) == 1) for j in range(8)])
                labels.append(a)
            env.step(MOVES[a])
            moves.append(str(a))
        assert env.status is Status.SUCCESS
        append(HERE/"T01-witnesses.jsonl", dict(name=row["name"], moves="".join(moves),
                                                status=env.status.name, omitted_reverse=omitted))
    x = torch.from_numpy(np.stack(features)).to(device)
    ins, valid, lab = [torch.as_tensor(z, device=device) for z in (rows,masks,labels)]
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    def predict(ids):
        out = net(x[ids])[torch.arange(len(ids), device=device), ins[ids]]
        return out.masked_fill(~valid[ids], -1e4)
    for epoch in range(8):
        losses = []
        for batch in torch.randperm(len(x), device=device).split(128):
            loss = torch.nn.functional.cross_entropy(predict(batch), lab[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        with torch.no_grad():
            pred = predict(torch.arange(len(x), device=device)).argmax(-1)
            eligible = valid.sum(1) > 1
            append(HERE/"T01-fit.jsonl", dict(epoch=epoch+1, examples=len(x),
                   loss=float(np.mean(losses)), accuracy=(pred==lab).float().mean().item(),
                   choices=int(eligible.sum()), choice_accuracy=(pred[eligible]==lab[eligible]).float().mean().item()))
    save_net(net, "T01-prepared.pt")


def reward(row):
    return (row["success"] + .08 * (row["refuels"] > 0) + .08 * (row["repairs"] > 0)
            - min(.20, .002 * row["steps"]))


def train(rule):
    bank = read_rows(TRAIN)
    device = cuda()
    # Одинаковая последовательность карт и шумов для двух ветвей.
    rng = np.random.default_rng(7420)
    noise = torch.Generator(device=device).manual_seed(7421)
    net = load_net("T01-prepared.pt", device)
    bias = net.head.bias
    original = bias.detach().clone()
    opt = torch.optim.Adam([bias], lr=.035)
    sigma = .35
    for u in range(1,9):
        before = bias.detach().clone()
        gradient = torch.zeros_like(before)
        returns = []
        for pair in range(8):
            row = bank[int(rng.integers(len(bank)))]
            epsilon = torch.randn(bias.shape, generator=noise, device=device)
            rewards = []
            for sign in (1, -1):
                with torch.no_grad():
                    bias.copy_(before + sign*sigma*epsilon)
                result = episode(row, Actor(net, "P", rule))
                r = reward(result)
                append(HERE/f"R01-{rule}-episodes.jsonl",
                       dict(update=u, pair=pair, sign=sign, reward=r, **result))
                rewards.append(r)
            # d_mu log N(theta;mu,sigma²) = (theta-mu)/sigma².
            gradient.add_(epsilon, alpha=(rewards[0]-rewards[1])/(2*sigma*8))
            returns.append(rewards)
        with torch.no_grad():
            bias.copy_(before)
        opt.zero_grad()
        bias.grad = -gradient
        opt.step()
        save_net(net, f"R01-{rule}-u{u:02d}.pt")
        metrics = dict(update=u, device=str(bias.device), sigma=sigma, gradient=gradient.norm().item(),
                       step_l2=(bias.detach()-before).norm().item(),
                       total_l2=(bias.detach()-original).norm().item(), rewards=returns)
        append(HERE/f"R01-{rule}-updates.jsonl", metrics)
        print(rule,u,metrics["gradient"],metrics["total_l2"],flush=True)


def evaluate(tag, mode, rule, weight, bank):
    net = load_net(weight)
    all_rows = []
    for case in bank:
        row = episode(case, Actor(net, mode, rule), audit=True)
        append(HERE/f"{tag}.jsonl", row)
        all_rows.append(row)
    assert len({r["name"] for r in all_rows}) == len(bank) == 100
    save(HERE/f"{tag}-score.json", dict(tag=tag, mode=mode, rule=rule, weights=weight, sha256=sha(HERE/weight),
         success=sum(r["success"] for r in all_rows), status=dict(Counter(r["status"] for r in all_rows)),
         families={f:sum(r["success"] for r in all_rows if r["family"] == f)
                   for f in sorted({r["family"] for r in all_rows})},
         totals={k:sum(r[k] for r in all_rows) for k in ("steps","closed_ports","closed_steps","switches",
                 "changed_driver","changed_rule_same_view","junctions","repairs","refuels")}))
    print(tag,sum(r["success"] for r in all_rows),flush=True)


def dev(stage):
    bank = read_rows(DEV)
    if sha(G05) != DIGEST[G05]:
        raise ValueError("G05 SHA")
    if stage == "D01-before":
        evaluate("D01-hi", "H", "cycle", "T01-initial.pt", bank)
        for mode in ("H", "C", "P"):
            evaluate("D01-pre-"+mode, mode, "cycle", "T01-prepared.pt", bank)
    else:
        for mode in ("H", "P", "C"):
            for rule in ("cycle", "independent"):
                evaluate(f"D01-{mode}-{rule}", mode, rule, "R01-cycle-u08.pt", bank)
        evaluate("D01-own-independent","H","independent","R01-independent-u08.pt", bank)


def sources():
    files = [HERE/"ports.py",HERE/"series.py",HERE/"pilot.py",ROOT/"results/E-0018/policy.py",
             G05]
    guarded = ROOT/"results/E-0021/conditional/guarded"
    files += [guarded/(name+".py") for name in ("policy_impl", "direction_base", "route_base")]
    files += [ROOT/"maze"/(name+".py") for name in ("environment","levels","grid","interface","memory")]
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


if __name__ == "__main__":
    stage, = sys.argv[1:]
    if stage not in ("T01", "R01-cycle","R01-independent","D01-before","D01-after"):
        raise ValueError(stage)
    save(HERE/f"{stage}-started.json", dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
         source=sources(), python=platform.python_version(), numpy=np.__version__, torch=torch.__version__))
    start = time.perf_counter()
    try:
        if stage == "T01":
            prepare()
        elif stage.startswith("R01"):
            train(stage.split("-")[1])
        else:
            dev(stage)
    except BaseException:
        save(HERE/f"{stage}-failed.json", dict(error=traceback.format_exc(), seconds=time.perf_counter()-start))
        raise
    save(HERE/f"{stage}-complete.json", dict(seconds=time.perf_counter()-start,
         cuda=torch.cuda.get_device_name(0) if stage.startswith(("T","R")) else None,
         peak_allocated=torch.cuda.max_memory_allocated() if stage.startswith(("T","R")) else 0))

