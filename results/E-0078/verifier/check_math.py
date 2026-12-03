"""V78-MATH-1. Compare deployed aggregation with scalar enumeration and finite differences."""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
sys.path[:0] = [str(EXP), str(ROOT / "results/E-0018"), str(ROOT)]
import torch
from mass_policy import Model


def reference(scores, groups, mode, base, fraction):
    weights = [math.exp(z - max(scores)) for z in scores]
    groups_of_weights = [[w for g, w in zip(groups, weights) if g == a] for a in range(8)]
    totals = [sum(items) if mode == "SUM" else max(items, default=0.) for items in groups_of_weights]
    return [(1 - fraction) * s / sum(totals) + fraction * (a == base) for a, s in enumerate(totals)]


def run(net, scores, groups, mode, base, b):
    net.max_mode.fill_(mode == "MAX")
    net.base_mass.fill_(b)
    logits = torch.tensor(scores, dtype=torch.float64, requires_grad=True)
    inputs = torch.zeros(len(groups), 36, dtype=torch.float64)
    dist = net(inputs, logits, torch.tensor(groups), torch.tensor(base))
    actual = dist.detach().tolist()
    expected = reference(scores, groups, mode, base, b)
    assert max(abs(p - q) for p, q in zip(actual, expected)) < 1e-12
    return dist, logits, {"mode": mode, "groups": groups, "logits": scores, "base": base,
                          "b": b, "probabilities": actual, "argmax": int(dist.argmax())}


def main():
    torch.set_num_threads(1)
    net = Model().double().eval()
    records = []
    for mode in ("SUM", "MAX"):
        for b in (0., .22, .40):
            scores = list(map(math.log, [.29, .25, .43, .03]))
            groups = [1, 1, 0, 2]
            dist, z, record = run(net, scores, groups, mode, 7, b)
            gradient = torch.autograd.grad(dist[1].log(), z)[0].tolist()
            step = 1e-5
            fd = []
            for i in range(len(scores)):
                plus, minus = scores.copy(), scores.copy()
                plus[i] += step
                minus[i] -= step
                fd.append((math.log(reference(plus, groups, mode, 7, b)[1]) -
                           math.log(reference(minus, groups, mode, 7, b)[1])) / (2 * step))
            record["gradient"] = gradient
            record["max_abs_fd_error"] = max(abs(a - k) for a, k in zip(gradient, fd))
            assert record["max_abs_fd_error"] < 1e-7
            records.append(record)
        for scores, groups, base in (([0., 0.], [2, 1], 1), ([0., 1.], [2, 2], 2),
                                    ([0., 0., 1.], [1, 1, 0], 0)):
            dist, z, record = run(net, scores, groups, mode, base, 0.)
            grad = torch.autograd.grad(dist[groups[0]].log(), z)[0].tolist()
            assert abs(sum(grad)) < 1e-12
            if len(set(groups)) == 1:
                assert max(map(abs, grad)) < 1e-12
            if groups == [2, 1]:
                assert int(dist.argmax()) == 1
            if groups == [1, 1, 0]:
                assert abs(grad[0] - grad[1]) < 1e-12
                if mode == "MAX":
                    # Equal local members share the subgradient of the maximum.
                    assert abs(grad[0] + grad[1] - (1 - dist[1].item())) < 1e-12
            record["gradient"] = grad
            records.append(record)
    with (HERE / "V78-MATH-1.json").open("x", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


if __name__ == "__main__":
    main()
