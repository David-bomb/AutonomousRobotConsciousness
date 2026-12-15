"""Fixed CP panels, source pins, immutable run directories and physical call logs."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from policy_impl import BlindView, HERE, MOVES, Portfolio, ROOT, routing_features
from maze.environment import Environment, Status
from maze.levels import Level

RUN = HERE / "runs"
TRAIN = ROOT / "results/E-0020/train-t01/train.jsonl"
DEV = ROOT / "results/E-0018/data/dev.jsonl"
ROLES = ROOT / "results/E-0041/runs/Y-SPLIT0/split.json"
BASE = ROOT / "results/E-0041/runs/Y05/frozen.pt"
PINS = {TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
        DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        ROLES:"bc3c8fb42dc37346a44915395a7a49d057f4e78b5144edda08ffc1a3f56a2d5d",
        BASE:"a1317dfd93dbd5bedc4402d676724a02170244384c425cec638f39e7c859ec9a"}


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def checked(p):
    if p in PINS and sha(p) != PINS[p]:
        raise ValueError(f"source changed: {p}")
    return p


def rows(p):
    return [json.loads(v) for v in checked(p).read_bytes().splitlines()]


def read(p):
    return json.loads(checked(p).read_bytes())


def dump(p, value):
    with p.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def append(p, value):
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")


def start(phase):
    out = RUN / phase
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(79001)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dump(out / "start.json", dict(phase=phase, utc=datetime.now(timezone.utc).isoformat(),
         torch=torch.__version__, numpy=np.__version__, threads=1,
         source={p.name:sha(p) for p in HERE.glob("*.py")}, pins={str(p.relative_to(ROOT)):h for p,h in PINS.items()},
         protocol_sha=sha(HERE / "protocol.md"), review_sha=sha(HERE / "review.md")))
    return out


def panels():
    folder = RUN / "CP-LOCK"
    if sha(folder/"split.json") != read(folder/"manifest.json")["split"]:
        raise ValueError("split changed")
    return read(folder/"split.json")


def model(weights):
    net = Portfolio()
    net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    return net.eval()


def drive(out, ident, r, encoder, net, member=None, noise=None, shared=None):
    append(out/"calls.jsonl", dict(id=ident, name=r["name"], utc=datetime.now(timezone.utc).isoformat()))
    e = Environment(Level.parse("\n".join([r["name"], f'{r["fuel"]} {r["health"]}', *r["grid"]])))
    draws = None if noise is None else noise.random(e.limit)
    decisions, moves = [], []
    selected = member
    initial = None
    while e.status is Status.RUNNING:
        v = BlindView.observe(e.view)
        if initial is None or member is None:
            f = routing_features(v)
            if initial is None:
                initial = f
            elif not np.array_equal(f, initial):
                raise ValueError("static public features changed")
            if member is None:
                with torch.no_grad():
                    choice = int(net.router(torch.from_numpy(f)).item() > 0)
                if selected is not None and selected != choice:
                    raise ValueError("router changed members")
                selected = choice
        a, b, features = encoder.encode(v)
        move = a
        if features is not None:
            head = net.members[selected]
            cached = None if shared is None else shared.get(v)
            if cached is None:
                with torch.no_grad():
                    x = torch.as_tensor(features, device=next(head.parameters()).device)
                    logit = head(x, selected == 0)
                    cached = (float(logit.sigmoid().item()), bool(logit.item() > 0))
                if shared is not None:
                    shared[v] = cached
            prob, greedy = cached
            second = greedy if draws is None else draws[e.steps] < prob
            if second:
                move = b
            if draws is not None:
                decisions.append((features, int(second), e.steps, prob))
        moves.append(str(move))
        e.step(MOVES[move])
    row = dict(id=ident, name=r["name"], family=r["family"], status=e.status.name,
               success=int(e.status is Status.SUCCESS), steps=e.steps, moves="".join(moves),
               refuels=e.refuels, repairs=e.repairs, member=selected, start_features=initial.tolist())
    append(out/"episodes.jsonl", row)
    return row, decisions
