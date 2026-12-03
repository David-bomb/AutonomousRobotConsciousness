"""V77-MATH-1. Compare production geometry to the saved independent enumeration."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from v_math import cases

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "results/E-0018"), str(ROOT)]
import policy_impl
from policy_impl import BlindView, MOVES, Policy, Head
from steiner import Grid


def main():
    torch.set_num_threads(1)
    ref = json.loads((HERE / "V77-MATH-1-oracle.json").read_bytes())["cases"]
    reports = []
    for label, (roads, p, t, extra) in cases().items():
        symbols = {extra: "F", t: "B"}
        memory = tuple("".join(symbols.get((x,y), "." if (x,y) in roads else "#") for x in range(7)) for y in range(6))
        idx = lambda q: 7*q[1]+q[0]
        for flat in (False, True):
            mask, l, cost, _ = Grid(memory,idx(t),flat).proposals(idx(p),idx(t))
            seen = []
            for mode, flags in zip(("independent", "joint"), mask):
                actual = sorted([p[0]+m.value[0],p[1]+m.value[1]] for m, f in zip(MOVES,flags) if f)
                assert actual == ref[label][mode]["first"]
                seen.append(actual)
            assert l == idx(extra) and cost == 10 * ref[label]["joint"]["cost"]
            reports.append(dict(label=label, flat=flat, independent_joint=seen, cost=cost, landmark=l))
    publics = []
    for label in ("top_cut", "bottom_cut"):
        d = ref[label]["public"].copy()
        for k in ("window", "memory", "position"):
            d[k] = tuple(d[k])
        publics.append(BlindView(**d))
    assert publics[0] == publics[1]
    modes = []
    for mode in ("U", "I", "S"):
        policy = Policy(Head(), mode)
        first = policy.encode(publics[0])
        policy.encode.cache_clear()
        second = policy.encode(publics[1])
        assert all(np.array_equal(a,b) for a,b in zip(first[:3], second[:3]))
        assert all(np.array_equal(a,b) for a,b in zip(first[3], second[3]))
        v = publics[0]
        legal = np.array([all(c != "#" for c in (v.window[1+dy][1+dx],v.window[1][1+dx],v.window[1+dy][1]))
                          for dx,dy in (m.value for m in MOVES)])
        geo, l, value, _, t, _ = first[3]
        a = policy(v)
        assert not (geo & ~legal).any() and legal[MOVES.index(a)] and first[2][MOVES.index(a)]
        modes.append(dict(mode=mode,target=int(t),extra=None if l is None else int(l),cost=value,
                          geometry=geo.tolist(),allowed=first[2].tolist(),command=a.name))
    assert len({r["target"] for r in modes}) == 1
    diag = MOVES.index(next(m for m in MOVES if m.value == (1,1)))
    measured = []
    for board in ((".?", "?B"), (".#", "?B"), ("F.R.B", ".FR.."), ("F...B", ".FR.."), ("F...B", ".F.F.")):
        width = len(board[0])
        t = "".join(board).index("B")
        g = Grid(board,t,False)
        measured.append(dict(board=board, extra=g.extra(0,t), diagonal=int(g.end[0,diag]), price=int(g.price[0,diag])))
    assert measured[0]["price"] == 14 and measured[0]["diagonal"] == 3 and measured[1]["diagonal"] == -1
    assert [r["extra"] for r in measured[2:]] == [2,7,6]
    output = dict(all_pass=True, networks=reports, public=modes, costs_priorities=measured,
                  hashes={p.name: sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(policy_impl.__file__),HERE.parent/"steiner.py")})
    with (HERE / "V77-MATH-1-decoder.json").open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(json.dumps({k:v for k,v in output.items() if k != "networks"}))


if __name__ == "__main__":
    main()
