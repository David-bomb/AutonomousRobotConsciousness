"""V72-MATH-1. Independent exact sums over trajectories, positions and actions."""
from fractions import Fraction as F
import json
from pathlib import Path


def fixed(probs, returns, temp):
    baseline = sum(p * q for p, q in zip(probs, returns))
    # Differentiate sum_a pi_a Q_a with respect to each physical logit.
    expected = [p * (q - baseline) / temp for p, q in zip(probs, returns)]
    draws = [[(returns[j] - baseline) * ((i == j) - p) / temp for i, p in enumerate(probs)]
             for j in range(len(probs))]
    mean = [sum(p * g[i] for p, g in zip(probs, draws)) for i in range(len(probs))]
    variance = [sum(p * (g[i] - mean[i]) ** 2 for p, g in zip(probs, draws)) for i in range(len(probs))]
    return dict(p=probs, q=returns, temp=temp, mean_s=mean, a=expected, variance=variance, draws=draws)


def tree(p, q):
    # The original path determines N and the reservoir; each branch uses fresh continuation randomness.
    paths = [(1-p, (0,)), (p * (1-q), (1, 0)), (p*q, (1, 1))]
    ga, gs, missing_n = [[F(0), F(0)] for _ in range(3)]
    root_mass = root_long = F(0)
    for path_mass, actions in paths:
        n = len(actions)
        for depth in range(n):
            root_chance = path_mass / n
            if depth == 0:
                root_mass += root_chance
                root_long += root_chance * actions[0]
                futures = [(1-q, [0, 0]), (q, [0, 1])]
                chance = p
            else:
                futures = [(F(1), [0, 1])]
                chance = q
            for fmass, returns in futures:
                probs = [1-chance, chance]
                stats = fixed(probs, returns, F(1))
                mass = root_chance * fmass
                ga[depth] += n * mass * stats["a"][1]
                missing_n[depth] += mass * stats["a"][1]
                for j, draw in enumerate(stats["draws"]):
                    gs[depth] += n * mass * probs[j] * draw[1]
    target = [p*(1-p)*q, p*q*(1-q)]
    bad_target = [target[0] * (1-p/2), target[1] / 2]
    return dict(p=p, q=q, target=target, a=ga, s=gs, missing_n=missing_n, biased_formula=bad_target,
                original_long_at_root=root_long/root_mass, original_formula=p/(2-p))


def main():
    cases = [fixed([F(1,2), F(1,2)], [0, 1], F(4,5)),
             fixed([F(2,7), F(5,7)], [0, 1], F(4,5)),
             fixed([F(3,8), F(1,8), F(1,2)], [2, 2, 2], F(4,5)),
             fixed([F(1,8), F(1,4), F(3,8), F(1,4)], [1, F(2,5), 1, -1], F(4,5))]
    trees = [tree(p, q) for p, q in ((F(1,5), F(2,3)), (F(1,2), F(1,2)), (F(4,5), F(1,3)))]
    tests = dict(mean=all(c["mean_s"] == c["a"] for c in cases),
                 zero_noise=not any(cases[0]["variance"]), positive_noise=all(v > 0 for v in cases[1]["variance"]),
                 equal_returns=not any(cases[2]["a"]) and not any(cases[2]["variance"]),
                 true_gradient=all(t["a"] == t["s"] == t["target"] for t in trees),
                 missing_multiplier=all(t["missing_n"] == t["biased_formula"] != t["target"] for t in trees),
                 selection_bias=all(t["original_long_at_root"] == t["original_formula"] != t["p"] for t in trees))
    with Path(__file__).with_name("V72-MATH-1.json").open("x", encoding="utf-8") as f:
        json.dump(dict(tests=tests, roots=cases, trees=trees), f, default=str, indent=2)
    print(json.dumps(tests))
    return not all(tests.values())


if __name__ == "__main__":
    raise SystemExit(main())
