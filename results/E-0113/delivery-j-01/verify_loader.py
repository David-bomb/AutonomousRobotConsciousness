"""Проверка чисел и команд J на синтетических наблюдениях, без карт.

Одинаковая раскладка пакета требует побитового равенства на каждом
устройстве. Для разных позиций на CPU порог выбран после диагностики
исходного отказа verify_synthetic.py. Метрики устройств считаются отдельно.
"""
from pathlib import Path
import hashlib
import json
import os
import sys

from verify_synthetic import Move, fixtures, j, loader, np, s, torch

HERE = Path(__file__).resolve().parent
CPU_POSITION_LIMIT = 1.e-6


def run(device):
    if device == "cuda":
        profile = s.setup(11309)
    else:
        s.check(device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU isolation")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        profile = dict(device=device, torch=str(torch.__version__), threads=torch.get_num_threads())

    rng = torch.get_rng_state().clone()
    gpu_rng = torch.cuda.get_rng_state().clone() if device == "cuda" else None
    policy = loader.load_policy(device=device)
    s.check(torch.equal(rng, torch.get_rng_state()), "CPU RNG")
    if gpu_rng is not None:
        s.check(torch.equal(gpu_rng, torch.cuda.get_rng_state()), "CUDA RNG")
    s.check(not policy._net.training and not any(p.requires_grad for p in policy._net.parameters()), "frozen")
    api = j.legacy()
    s.check(s.digest(loader.WEIGHTS) == loader.FILE_SHA, "weights")
    state = torch.load(loader.WEIGHTS, map_location="cpu", weights_only=True)
    raw = {k: v for k, v in state.items() if k not in ("head.beta", "head.shift")}
    s.check(j.st.tensors_digest(state) == loader.MODEL_SHA and
            j.st.tensors_digest(raw) == loader.PARENT_SHA, "identity")
    plain = api.Navigator("cnn")
    plain.load_state_dict(raw, strict=True)
    plain = plain.to(device).eval().requires_grad_(False)
    initial = api.Navigator("cnn").to(device).eval().requires_grad_(False)
    ref = j.add_head(initial, state["head.beta"].to(device))
    ref.load_state_dict(state, strict=True)
    ref.eval().requires_grad_(False)
    j.invariant(ref)

    @torch.no_grad()
    def original(views, model=ref):
        if device == "cuda":
            return np.stack(j.predict(api, model, views))
        items = [api.encode(v) for v in views]
        inputs = api.batch(items + [items[0]] * (32 - len(items)), "cpu")
        return model(*inputs)[:len(items)].numpy()

    metrics = {}

    def compare(key, left, right):
        s.check(left.shape == right.shape and left.dtype == right.dtype == np.float32 and
                np.isfinite(left).all() and np.isfinite(right).all(), "raw scores")
        m = metrics.setdefault(key, dict(n=0, commands=0, elements=0, maximum=0., margin=1.e8))
        m["n"] += len(left)
        m["commands"] += int((left.argmax(1) != right.argmax(1)).sum())
        m["elements"] += int((left.view("uint32") != right.view("uint32")).sum())
        m["maximum"] = max(m["maximum"], float(abs(left - right).max()))
        for v in (left, right):
            top = np.sort(v, axis=1)
            m["margin"] = min(m["margin"], float((top[:, -1] - top[:, -2]).min()))

    def evaluate(views):
        left, right = policy.scores(views), original(views)
        compare("same_batch", left, right)
        compare("repeat", left, policy.scores(views))
        compare("repeat_reference", right, original(views))
        return left

    views = fixtures()
    s.check(len(views) == 36, "fixture count")
    z = np.concatenate([evaluate(views[:32]), evaluate(views[32:])])
    base = np.concatenate([original(views[:32], plain), original(views[32:], plain)])
    for moved, label in [(None, "starts"), (False, "hits"), (True, "moved")]:
        idx = [i for i, v in enumerate(views) if v.moved is moved]
        s.check(len(idx) == 12, "move coverage")
        compare(label, z[idx], base[idx])
    for i, v in enumerate(views):
        repeated = evaluate([v] * 32)
        single = evaluate([v])
        s.check(policy(v) is tuple(Move)[int(single[0].argmax())], "action")
        compare("single", single, z[i:i + 1])
        compare("padding", single, repeated[:1])
        compare("position", repeated[1:], np.repeat(repeated[:1], 31, axis=0))
        idx = [(i + h) % 36 for h in range(32)]
        batch = evaluate([views[k] for k in idx])
        compare("neighbors", batch[:1], single)
        compare("neighbors_positions", batch, z[idx])
        pos = i % 32
        compare("fixed_position", repeated[pos:pos + 1], z[i:i + 1])
    for size in (2, 7, 16, 31, 32):
        idx = [(35 - i * 5) % 36 for i in range(size)]
        compare("reorder", evaluate([views[i] for i in idx]), z[idx])

    s.check(metrics["same_batch"]["n"] == 2464 and metrics["starts"]["elements"] > 0, "coverage")
    changed_position = {"single", "position", "neighbors_positions", "reorder"}
    for k, m in metrics.items():
        if k == "starts":
            continue  # Разные модели на старте должны допускать разное поведение.
        s.check(m["commands"] == 0, ("commands", k, m))
        if device == "cpu" and k in changed_position:
            s.check(m["maximum"] <= CPU_POSITION_LIMIT and m["margin"] > 2 * m["maximum"],
                    ("CPU row position", k, m))
        else:
            s.check(m["elements"] == 0, ("bitwise", k, m))

    rejected = 0
    for invalid in ([], [object()], [views[0]] * 33):
        try:
            policy.scores(invalid)
        except TypeError:
            rejected += 1
    try:
        loader.load_policy(HERE / "loader.py", device=device)
    except ValueError:
        rejected += 1
    s.check(rejected == 4 and not s.READS, "input checks or panel read")
    s.check(j.st.tensors_digest(policy._net.state_dict()) == loader.MODEL_SHA, "mutation")
    return dict(device=device, profile=profile, cases=len(views), first=12, hits=12, moved=12,
                rejected=rejected, panels_read=len(s.READS), weights=loader.FILE_SHA, net=loader.MODEL_SHA,
                encoder=loader.SOURCE_SHA, loader=s.digest(HERE / "loader.py"), check=s.digest(Path(__file__)),
                fixtures=s.digest(HERE / "verify_synthetic.py"), measure=metrics, commands=z.argmax(1).tolist(),
                logits=z.tolist(), logits_sha256=hashlib.sha256(z.astype("<f4", copy=False).tobytes()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), allow_nan=False))
