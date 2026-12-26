"""I00-I03. Exactly two whitelisted development banks. Native full episodes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / "results/E-0018"
sys.path[:0] = [str(ROOT), str(OLD)]

import numpy as np
import torch
from policy_impl import Network, Policy
from policy import MOVES, BlindView
from maze.environment import Environment, Status
from maze.levels import Level


SEED = 20361
DIGESTS = {"train": "e219d33909baff8134ad24dd7023ff5c9e851e8911ed26eef3fed9782b05ee65",
           "dev": "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bank(split):
    path = OLD / "data" / (split + ".jsonl")
    if sha(path) != DIGESTS[split]:
        raise ValueError(f"{split} hash mismatch")
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        level = Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]]))
        cases.append((row["family"], level))
    return cases


def append(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def trip(case, net, *, rng=None, single=False):
    family, level = case
    env = Environment(level)
    agent = Policy(net, single=single)
    device = next(net.parameters()).device
    moves, choices = [], []
    while env.status is Status.RUNNING:
        view = BlindView.observe(env.view)
        if rng is None:
            action = agent(view)
        else:
            xx, pp = agent.encoder.encode(view)
            with torch.no_grad():
                logits = net(torch.from_numpy(xx).to(device), torch.from_numpy(pp).to(device))
                prob = (logits / .9).softmax(-1).cpu().numpy().astype(np.float64)
            index = int(rng.choice(8, p=prob/prob.sum()))
            action = MOVES[index]
            choices.append((xx, pp, index))
        moves.append(str(MOVES.index(action)))
        env.step(action)
    row = dict(name=level.title, family=family, status=env.status.name,
               success=int(env.status is Status.SUCCESS), steps=env.steps,
               refuels=env.refuels, repairs=env.repairs, moves="".join(moves))
    return row, choices


def evaluate(cases, net, out, tag, *, single=False):
    net = net.to("cpu").eval()
    rows = []
    for case in cases:
        row, _ = trip(case, net, single=single)
        append(out / f"{tag}.jsonl", row)
        rows.append(row)
    summary = dict(tag=tag, success=sum(r["success"] for r in rows),
                   successful_steps=sum(r["steps"] for r in rows if r["success"]),
                   reasons=dict(Counter(r["status"] for r in rows)),
                   families={f: sum(r["success"] for r in rows if r["family"] == f)
                             for f in sorted({r["family"] for r in rows})})
    append(out / "scores.jsonl", summary)
    print(summary, flush=True)
    return summary


def train_update(cases, net, optimizer, rng, out, index):
    net = net.to("cuda").train()
    original = {k: v.detach().clone() for k,v in net.named_parameters()}
    optimizer.zero_grad()
    panel = []
    for case in cases:
        row, choices = trip(case, net, rng=rng)
        reward = row["success"] - .002 * min(100, row["steps"])
        append(out / "train.jsonl", {**row, "update": index, "reward": reward})
        xx, pp, aa = zip(*choices)
        for start in range(0, len(aa), 256):
            sl = slice(start, start+256)
            x = torch.from_numpy(np.stack(xx[sl])).cuda()
            p = torch.from_numpy(np.stack(pp[sl])).cuda()
            a = torch.tensor(aa[sl], device="cuda")
            logits = net(x, p)
            if not start:
                panel.append((x[:8], p[:8], logits[:8].detach()))
            logp = (logits/.9).log_softmax(-1).gather(1, a[:, None]).sum()
            (-(reward-.5)*logp/len(cases)).backward()
    norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 2.))
    optimizer.step()
    with torch.no_grad():
        differences = {k: float((v-original[k]).abs().max()) for k,v in net.named_parameters()}
        changes = [(net(x,p)-old).abs().max().item() for x,p,old in panel]
        flips = sum(int((net(x,p).argmax(-1) != old.argmax(-1)).sum()) for x,p,old in panel)
    record = dict(update=index, gpu=torch.cuda.get_device_name(), device=str(next(net.parameters()).device),
                  torch=str(torch.__version__), peak_bytes=torch.cuda.max_memory_allocated(),
                  reserved_bytes=torch.cuda.max_memory_reserved(), grad_norm=norm,
                  max_weight_change=differences, max_logit_change=max(changes), changed_argmax=flips)
    append(out / "updates.jsonl", record)
    print("update",index, "peak", record["peak_bytes"], "delta",max(changes),flush=True)
    if index == 1 and (max(differences.values()) <= 0 or max(changes) <= 0):
        raise RuntimeError("no demonstrated CUDA actor update")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("initial","smoke","fit","ablate"))
    parser.add_argument("run_id")
    args = parser.parse_args()
    if not args.run_id.replace("-", "").isalnum():
        raise ValueError("invalid run id")
    out = HERE / "runs" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    net = Network()
    code = {p.name:sha(p) for p in (Path(__file__), HERE/"policy_impl.py", OLD/"policy.py")}
    append(out / "metadata.jsonl", dict(seed=SEED, hashes=code, banks=DIGESTS,
                                        phase=args.phase, start=time.time()))
    if args.phase == "initial":
        torch.save(net.state_dict(), out / "initial.pt")
        evaluate(bank("dev"), net, out, "initial")
        return
    if args.phase == "ablate":
        net.load_state_dict(torch.load(HERE / "runs/I02/frozen.pt", weights_only=True))
        evaluate(bank("dev"), net, out, "single", single=True)
        return
    train_cases = bank("train")
    groups = {f:[c for c in train_cases if c[0]==f] for f in sorted({c[0] for c in train_cases})}
    net = net.cuda()
    optimizer = torch.optim.Adam(net.parameters(), lr=.015)
    start = 1
    if args.phase == "fit":
        saved = torch.load(HERE / "runs/I01/resume.pt", map_location="cuda", weights_only=False)
        net.load_state_dict(saved["net"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        start = 2
    dev = bank("dev") if args.phase == "fit" else []
    best = None
    for index in range(start, 2 if args.phase=="smoke" else 26):
        cases = [group[int(rng.integers(len(group)))] for group in groups.values()]
        train_update(cases, net, optimizer, rng, out, index)
        torch.save(dict(net=net.state_dict(), optimizer=optimizer.state_dict(),
                        rng=rng.bit_generator.state), out/"resume.pt")
        if args.phase=="fit" and index-1 in (4,8,16,24):
            tag = f"rl-{index-1:02}"
            torch.save(net.state_dict(), out/f"{tag}.pt")
            evaluation_net = Network()
            evaluation_net.load_state_dict(net.state_dict())
            score = evaluate(dev, evaluation_net, out, tag)
            rank = (score["success"], -score["successful_steps"])
            if best is None or rank>best:
                best = rank
                torch.save(net.state_dict(), out/"frozen.pt")


if __name__ == "__main__":
    main()
