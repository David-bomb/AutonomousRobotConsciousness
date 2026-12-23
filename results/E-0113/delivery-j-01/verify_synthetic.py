"""Сверка загрузчика J с кодом обучения на искусственных наблюдениях, без поездок."""
from pathlib import Path
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import scope113 as s

s.install("report")
sys.path.insert(0, str(HERE))
import torch
import numpy as np
import jpolicy113 as j
import loader
from maze.interface import Move
from policy import BlindView


def fixtures():
    cases = []
    for h, w in [(8, 9), (31, 17), (64, 64)]:
        for d_f, d_r in [(None, None), (3, None), (None, 2), (1, 1)]:
            for action, moved in ((None, None), (Move.NORTH, False), (Move.EAST, True)):
                x, y = (4 if moved else 3), 3
                rows = [["?"] * w for _ in range(h)]
                rows[3][3] = "A"
                rows[2][3] = "#"
                for b in range(y-1, y+2):
                    for a in range(x-1, x+2):
                        if rows[b][a] == "?":
                            rows[b][a] = "."
                if d_f is not None:
                    rows[y][x+d_f] = "F"
                if d_r is not None:
                    rows[y+d_r][x] = "R"
                rows[h-2][w-2] = "B"
                memory = tuple("".join(row) for row in rows)
                window = tuple(row[x-1:x+2] for row in memory[y-1:y+2])
                cases.append(BlindView(memory,window,(x,y),w-2-x,h-2-y,d_f,d_r,action,moved))
    return cases


def run(device):
    if device == "cuda":
        profile = s.setup(11309)
    else:
        s.check(device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "isolate CPU")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        profile = dict(device=device, torch=str(torch.__version__), threads=torch.get_num_threads())
    rng = torch.get_rng_state().clone()
    policy = loader.load_policy(device=device)
    s.check(torch.equal(rng,torch.get_rng_state()), "loader changed RNG")
    s.check(not policy._net.training and not any(p.requires_grad for p in policy._net.parameters()), "not frozen")
    api = j.legacy()
    blob = s.native(loader.WEIGHTS)
    s.check(s.digest(blob) == loader.FILE_SHA, "snapshot")
    state = torch.load(blob, map_location="cpu", weights_only=True)
    plain = api.Navigator("cnn")
    raw = {k:v for k,v in state.items() if k not in ("head.shift", "head.beta")}
    plain.load_state_dict(raw, strict=True)
    plain = plain.to(device).eval().requires_grad_(False)
    ref = j.add_head(api.Navigator("cnn").to(device).eval().requires_grad_(False),state["head.beta"].to(device))
    ref.load_state_dict(state,strict=True)
    ref.eval().requires_grad_(False)
    j.invariant(ref)
    s.check(j.st.tensors_digest(state)==loader.MODEL_SHA and
            j.st.tensors_digest(raw)==loader.PARENT_SHA, "logical identity")

    @torch.no_grad()
    def original(views, model=ref):
        if device == "cuda":
            return np.stack(j.predict(api, model, views))
        items = [api.encode(v) for v in views]
        inputs = api.batch(items + [items[0]] * (32-len(items)), "cpu")
        return model(*inputs)[:len(items)].numpy()

    views = fixtures()
    first = np.array([v.last_move is None for v in views])
    z = np.concatenate([policy.scores(views[:32]),policy.scores(views[32:])])
    want = np.concatenate([original(views[:32]), original(views[32:])])
    base = np.concatenate([original(views[:32], plain),original(views[32:], plain)])
    s.check(z.shape == (36,8) and np.array_equal(z,want), "not original")
    s.check(np.array_equal(z[~first],base[~first]) and not np.array_equal(z[first],base[first]),
            "first attempt gate")
    for i,v in enumerate(views):
        s.check(np.array_equal(policy.scores([v])[0],z[i]), "padded singleton")
        s.check(policy(v) is tuple(Move)[int(want[i].argmax())], "action type or choice")
    for size in (2,7,16,31,32):
        idx = [(35-i*5)%36 for i in range(size)]
        s.check(np.array_equal(policy.scores([views[i] for i in idx]),z[idx]), "batch dependence")
    rejected = 0
    for bad in ([], [object()], [views[0]]*33):
        try:
            policy.scores(bad)
        except TypeError:
            rejected += 1
    try:
        loader.load_policy(HERE/"loader.py",device=device)
    except ValueError:
        rejected += 1
    s.check(rejected==4 and not s.READS, "input checks or panel read")
    s.check(j.st.tensors_digest(policy._net.state_dict())==loader.MODEL_SHA, "mutation")
    return dict(device=device,profile=profile,cases=len(views),first=int(first.sum()),
                hits=sum(v.moved is False for v in views),moved=sum(v.moved is True for v in views),
                rejected=rejected,panels_read=len(s.READS),weights=loader.FILE_SHA,net=loader.MODEL_SHA,
                encoder=loader.SOURCE_SHA,loader=s.digest(HERE/"loader.py"),check=s.digest(Path(__file__)),
                commands=z.argmax(1).tolist(),logits=z.tolist(),
                logits_sha256=hashlib.sha256(z.astype("<f4",copy=False).tobytes()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]),allow_nan=False))
