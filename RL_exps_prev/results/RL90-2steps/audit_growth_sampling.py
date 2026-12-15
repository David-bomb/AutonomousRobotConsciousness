"""Compare importance masses against exact separately enumerated original growth histories."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import sys
import numpy as np
from prepare_wave3 import HERE, SURVEY, digest, encode, put
sys.path.insert(0, str(SURVEY))
from growth_sampling import propose


def exact(cols, rows, branching):
    n = cols * rows
    edges = []
    neighbours = [[] for _ in range(n)]
    for u in range(n):
        for v in ([u+1] if u % cols < cols-1 else []) + ([u+cols] if u // cols < rows-1 else []):
            bit = 1 << len(edges)
            edges.append((u, v))
            neighbours[u].append((v, bit))
            neighbours[v].append((u, bit))
    @lru_cache(None)
    def expand(stack, visited):
        options = [(p, [(q, e) for q, e in neighbours[p] if q not in visited]) for p in stack]
        options = [(p, v) for p, v in options if v]
        if not options:
            return {0: Fraction(1)}
        parents = options if branching else options[-1:]
        result = Counter()
        for p, choices in parents:
            for q, edge in choices:
                nxt = tuple(sorted((*visited, q))) if branching else stack[:stack.index(p)+1] + (q,)
                for rest, mass in expand(nxt, visited | {q}).items():
                    result[edge | rest] += mass / (len(parents) * len(choices))
        return result
    counts = Counter()
    for root in range(n):
        for trees, mass in expand((root,), frozenset([root])).items():
            counts[trees] += mass / n
    assert sum(counts.values()) == 1
    return edges, counts


def check():
    reports = []
    for w0, h0 in ((2, 2), (3, 2)):
        w, h = 2*w0+1, 2*h0+1
        def position(v):
            return (2*(v//w0)+1)*w + 2*(v%w0)+1
        for branching in (False, True):
            edges, true = exact(w0, h0, branching)
            mids = [(position(a)+position(b))//2 for a,b in edges]
            for required, forbidden in ((0,0), (1,2), (3,0), (3,12), ((1<<len(edges))-1,0)):
                mem = bytearray(b"?"*(w*h))
                for j, p in enumerate(mids):
                    if required & (1<<j): mem[p] = ord(".")
                    if forbidden & (1<<j): mem[p] = ord("#")
                n = 40000
                maps, logs = propose(bytes(mem), w,h, int(branching), n, 291147021)
                codes = (maps[:,mids] != ord("#")) @ (2 ** np.arange(len(mids)))
                weights = np.exp(logs)
                total = expected_mass = 0.
                max_error = 0.
                assert set(codes.tolist()) <= set(true)
                for tree, prob in true.items():
                    target = float(prob) if tree & required == required and not tree & forbidden else 0.
                    chosen = weights[codes == tree]
                    estimate = chosen.sum()/n
                    se = np.sqrt(max(0., np.square(chosen).sum()/n - estimate**2)/n)
                    assert abs(estimate-target) <= 8*se + 2/n, (w0,h0,branching,tree,estimate,target)
                    max_error = max(max_error, abs(estimate-target))
                    expected_mass += target
                    total += estimate
                reports.append(dict(grid=[w0,h0],branching=branching,required=required,forbidden=forbidden,
                                    exact=expected_mass, observed=total, kept=len(logs), max_tree_error=max_error))
    put(SURVEY/"growth-sampler-audit.json", encode(dict(cases=reports, kernel=digest(SURVEY/"growth_sampler.dll"),
                                                        plan=digest(HERE/"growth-sampler-plan.json"))))
    print(len(reports), "cases, largest tree-mass error", max(r["max_tree_error"] for r in reports), flush=True)


if __name__ == "__main__":
    check()
