"""Функции потерь E-0103. Одна команда соответствует одному токену."""
import math
import torch

from runtime import tensors


def advantages(rewards, method, key, history):
    count = len(rewards)
    mean = sum(rewards) / count
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / count)
    current = [(r - mean) / (std + 1e-4) for r in rewards]
    if method != "dcpo":
        return current
    visits, n, total, sq = history.get(key, (0, 0, 0., 0.))
    visits += 1
    n += count
    total += sum(rewards)
    sq += sum(r * r for r in rewards)
    history[key] = (visits, n, total, sq)
    avg = total / n
    scale = math.sqrt(max(0., sq / n - avg ** 2)) + 1e-4
    result = []
    for r, a in zip(rewards, current):
        cumulative = (r - avg) / scale
        first = ((visits - 1) * a + cumulative) / visits
        second = (a + (visits - 1) * cumulative) / visits
        result.append(first if abs(first) < abs(second) else second)
    return result


def accepted(method, records):
    return method != "dapo" or 0 < sum(r["success"] for r in records) < len(records)


def token_loss(method, current, old, advantage, weight, preserve_scale):
    delta = current - old
    ratio = delta.exp()
    if method == "dcpo":
        prob = old.exp()
        lo = .5 + .5 * (1 - .64 / prob).clamp(min=0).sqrt()
        hi = (.5 + .5 * (1 + .8 / prob).sqrt()).clamp(max=10)
        # Dual cap for unfavorable actions (paper's maximum ratio is 10).
        ratio = torch.where(advantage < 0, ratio.clamp(max=10), ratio)
    else:
        lo, hi = .8, (1.28 if method == "dapo" else 1.2)
    objective = torch.minimum(ratio * advantage, ratio.clamp(lo, hi) * advantage)
    if method == "sapo":
        objective = objective + .1 * delta * ((advantage > 0) & (delta < 0))
    loss = -(objective * weight).mean()
    if method == "llds":
        loss = loss + .2 * preserve_scale * ((advantage >= 0) * (-delta).relu()).mean()
    fraction = ((ratio < lo) | (ratio > hi)).float().mean().detach()
    return loss, fraction


def sequence_term(mean_delta, advantage):
    ratio = mean_delta.exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(.9997, 1.0004) * advantage)


def logps(learner, part):
    states, actions, old = zip(*(r[:3] for r in part))
    scores = learner.net(*tensors(states)) / .25
    indices = torch.tensor(actions, device=scores.device)[:, None]
    current = scores.log_softmax(1).gather(1, indices)[:, 0]
    return current, current.new_tensor(old)


def update(learner):
    norm = torch.nn.utils.clip_grad_norm_(learner.net.parameters(), 1., error_if_nonfinite=True)
    learner.optim.step()
    learner.updates += 1
    return float(norm)


def fit_sequences(learner, paths, adv):
    # A complete trajectory gets one ratio even when it exceeds GPU minibatch size.
    # First pass finds exact dL/d(mean log r); recompute log probs in chunks at fixed weights.
    batch = learner.cfg["batch"]
    order = list(range(len(paths)))
    stats = []
    for _ in range(2):
        learner.rng.shuffle(order)
        for start in range(0, len(order), 4):
            indices = order[start:start+4]
            learner.optim.zero_grad(set_to_none=True)
            losses, clips = [], []
            for i in indices:
                path = paths[i]
                with torch.no_grad():
                    parts = []
                    for pos in range(0, len(path), batch):
                        cur, old = logps(learner, path[pos:pos+batch])
                        parts.append((cur - old).sum())
                    average = sum(parts) / len(path)
                average = average.detach().requires_grad_()
                loss = sequence_term(average, adv[i])
                coefficient, = torch.autograd.grad(loss, average)
                for pos in range(0, len(path), batch):
                    cur, _ = logps(learner, path[pos:pos+batch])
                    (cur.sum() * coefficient / (len(path) * len(indices))).backward()
                losses.append(float(loss.detach()))
                clips.append(float((average.exp().detach() < .9997) | (average.exp().detach() > 1.0004)))
            stats.append((sum(losses)/len(indices), sum(clips)/len(indices), update(learner)))
    return stats


def fit(learner, paths, adv, method):
    if method == "gspo":
        return fit_sequences(learner, paths, adv)
    count = sum(map(len, paths))
    kept = sum(len(p) for p,a in zip(paths, adv) if a >= 0)
    rows = []
    for path, a in zip(paths, adv):
        weight = count / (len(paths) * len(path))
        if method == "dcpo":
            weight *= len(paths)
        elif method == "dapo":
            weight = 1.
        rows.extend((*row, a, weight) for row in path)
    stats = []
    for _ in range(2):
        learner.rng.shuffle(rows)
        for pos in range(0, len(rows), learner.cfg["batch"]):
            part = rows[pos:pos + learner.cfg["batch"]]
            cur, old = logps(learner, part)
            a, w = cur.new_tensor([r[3:] for r in part]).T
            loss, fraction = token_loss(method, cur, old, a, w, count / max(1, kept))
            learner.optim.zero_grad(set_to_none=True)
            loss.backward()
            stats.append((float(loss.detach()), float(fraction), update(learner)))
    return stats
