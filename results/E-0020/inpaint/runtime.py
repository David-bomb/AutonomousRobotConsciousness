"""N00–N03. Shared closed bank loader, native trips and raw records."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from policy_impl import DIPLOM, HERE, Navigator, Policy, itinerary
from policy import MOVES, BlindView
from maze.environment import Environment, Status
from maze.levels import Level

BANKS = {
    "train": ("results/E-0018/data/train.jsonl", "e219d33909baff8134ad24dd7023ff5c9e851e8911ed26eef3fed9782b05ee65"),
    "extra": ("results/E-0020/train-extra/train.jsonl", "def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
    "dev": ("results/E-0018/data/dev.jsonl", "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"),
}
BASE = HERE.parent / "itinerary/runs/I02/frozen.pt"
BASE_HASH = "2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695"
LIMIT = 2 * 1024**3


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bank(split):
    path, expected = BANKS[split]
    source = DIPLOM / path
    if sha(source) != expected:
        raise ValueError(f"{split} digest mismatch")
    return [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]


def environment(row):
    text = "\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]])
    return Environment(Level.parse(text))


def write(out, name, obj):
    with (out / name).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, ensure_ascii=False) + "\n")


def gpu_stats():
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    return dict(device=torch.cuda.get_device_name(), allocated=allocated, reserved=reserved)


def start(run):
    out = HERE / "runs" / run
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20471)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., LIMIT/total), 0)
    torch.cuda.reset_peak_memory_stats()
    write(out, "run.jsonl", dict(run=run, status="started", time=time.time(),
                                  torch=str(torch.__version__), banks=BANKS,
                                  code={f.name:sha(f) for f in HERE.glob("*.py")}))
    return out


def restore(path):
    net = Navigator()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net


def trip(row, agent, rng=None):
    env = environment(row)
    trace, buffers = [], []
    while env.status is Status.RUNNING:
        view = BlindView.observe(env.view)
        if rng is None:
            move = agent(view)
            index = MOVES.index(move)
        else:
            features, prior = agent.encoder.encode(view)
            with torch.no_grad():
                logits = agent.net.head(torch.from_numpy(features).to(agent.device),
                                        torch.from_numpy(prior).to(agent.device))
                probs = (logits / .8).softmax(-1).cpu().numpy().astype(float)
            index = int(rng.choice(8, p=probs/probs.sum()))
            move = MOVES[index]
            buffers.append((features, prior, index))
        env.step(move)
        trace.append(str(index))
    result = dict(name=row["name"], family=row["family"], steps=env.steps,
                  success=int(env.status is Status.SUCCESS), status=env.status.name,
                  repairs=env.repairs, refuels=env.refuels, moves="".join(trace))
    return result, buffers


def evaluate(out, tag, net):
    net = net.to("cpu").eval()
    results = []
    for row in bank("dev"):
        result, _ = trip(row, Policy(net))
        write(out, tag+".jsonl", result)
        results.append(result)
    counts = Counter(r["family"] for r in results if r["success"])
    summary = dict(tag=tag, success=sum(counts.values()), n=len(results),
                   by_family={f:counts[f] for f in sorted({r["family"] for r in results})},
                   success_steps=sum(r["steps"] for r in results if r["success"]),
                   reasons=dict(Counter(r["status"] for r in results)))
    write(out, "scores.jsonl", summary)
    print(summary, flush=True)
    return summary


def initial(out):
    if sha(BASE) != BASE_HASH:
        raise ValueError("itinerary start mismatch")
    net = Navigator()
    net.head.load_state_dict(torch.load(BASE, map_location="cpu", weights_only=True))
    rows = bank("train")
    row = rows[0]
    view = BlindView.observe(environment(row).view)
    base_agent = itinerary.Policy(net.head)
    features, prior = base_agent.encoder.encode(view)
    expected = net.head(torch.from_numpy(features), torch.from_numpy(prior)).detach()
    actual = Policy(net).logits(view)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert MOVES[int(actual.argmax())] == base_agent(view)
    torch.save(net.state_dict(), out/"initial.pt")
    probe = restore(out/"initial.pt").cuda()
    height = max(len(r["grid"]) for r in rows)
    width = max(len(r["grid"][0]) for r in rows)
    extra = bank("extra")
    height = max(height,max(len(r["grid"]) for r in extra))
    width = max(width,max(len(r["grid"][0]) for r in extra))
    x = torch.zeros(8,6,height,width,device="cuda")
    loss = probe.roads(x).square().mean() + probe.roads(x).mean()
    loss.backward()
    write(out, "pilot.jsonl", dict(shape=list(x.shape), logit_difference=float((actual-expected).abs().max()),
                                   action=int(actual.argmax()), grad=float(probe.roads.out.bias.grad.abs().max()),
                                   start_hash=sha(out/"initial.pt"), **gpu_stats()))
    if gpu_stats()["reserved"] >= LIMIT:
        raise RuntimeError("GPU memory limit")
    del probe,x,loss
    torch.cuda.empty_cache()
    evaluate(out, "initial", net)

