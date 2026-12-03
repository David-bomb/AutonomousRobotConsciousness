from common import *
from topology import conditional, engine, FLOAT
from maze.grid import destination, cell
from maze.interface import Observation
from maze.memory import CellMemory
import ctypes, argparse

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--maps', type=int, default=240)
    cli.add_argument('--output', required=True)
    a = cli.parse_args()
    folder = HERE / a.output
    folder.mkdir(exist_ok=True)
    rows = bank('large')[6400:]
    np.random.default_rng(173547).shuffle(rows)
    rows = rows[:a.maps]
    lib = ctypes.CDLL(str(HERE / 'train_routes.dll'))
    I = np.ctypeslib.ndpointer(dtype='int32')
    S = np.ctypeslib.ndpointer(dtype='int16')
    lib.route_fields.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, I, S, S]
    lib.route_targets.argtypes = [S, ctypes.c_int, I, *[ctypes.c_int] * 4, S]
    native = engine('maps6400.bin', 'probe.dll')
    native.probe_readout.argtypes = [FLOAT]
    records = []
    for r in rows:
        g = tuple(r['grid'])
        w = len(g[0])
        h = len(g)
        flat = ''.join(g)
        sites = np.array([i for k in 'FRB' for i, c in enumerate(flat) if c == k], dtype='i4')
        oi = flat.index('A')
        pos = (oi % w, oi // w)
        g = tuple((row.replace('A', '.') for row in g))
        all_ = np.empty((5, w * h), 'i2')
        legs = np.empty((5, 2, w * h), 'i2')
        lib.route_fields(flat.encode(), w, h, sites, all_, legs)
        pts = [(int(s % w), int(s // w)) for s in sites]
        memory = CellMemory(w, h, {p: k for p, k in zip(pts, 'FFRRB') if k != 'B'})
        move = None
        prior = None
        pair = (None, None)
        rng = np.random.default_rng(int(r['geometry'][:10], 16))
        aim = int(rng.integers(5))
        caches = {}

        def costs(p, f, hp, t):
            if p == pts[4]:
                return 0
            if min(f, hp) <= 0:
                return 16000
            key = (p, f, hp, t % 2)
            if key not in caches:
                z = np.empty(5, 'i2')
                lib.route_targets(legs, w * h, sites, p[0] + p[1] * w, f, hp, t % 2, z)
                caches[key] = int(z.min())
            return caches[key]

        def step(p, f, hp, t):
            return (100 if p in pts[:2] else f - 1, 100 if p in pts[2:4] else hp - int(t % 2 == 0))
        for t in range(8):
            x, y = pos
            idx = x + y * w
            window = tuple((''.join((cell(g, x + i, y + j) for i in (-1, 0, 1))) for j in (-1, 0, 1)))
            mem = memory.update(pos, window)
            vals = [int(all_[:2, idx].min()), int(all_[2:4, idx].min())]
            f = r['fuel'] - t
            hp = r['health'] - t // 2
            if min(f, hp) <= 0:
                break
            moves = [(ix, m, q) for ix, m in enumerate(MOVES) if (q := destination(g, pos, m)) is not None]
            v = Observation(mem, window, pos, pts[4][0] - x, pts[4][1] - y, *vals, f, hp, move, True if t else None)
            if t in (0, 2, 5, 7):
                sample = conditional(v, pair, 28, 'maps6400.bin', 'probe.dll')
                old = costs(pos, f, hp, t)
                if sample is not None and old < 16000:
                    mask, out, info = sample
                    z = np.empty((3, 8, 7))
                    native.probe_readout(z)
                    kind = int(2 * hp - 1 - vals[1] < f - vals[0])
                    for ix, m, nxt in moves:
                        f1, h1 = step(nxt, f, hp, t + 1)
                        after = costs(nxt, f1, h1, t + 1)
                        rev = go = 16000
                        if nxt == pts[4]:
                            rev = go = 0
                        elif min(f1, h1) > 0:
                            for m2 in MOVES:
                                end = destination(g, nxt, m2)
                                if end is None:
                                    continue
                                f2, h2 = step(end, f1, h1, t + 2)
                                d = costs(end, f2, h2, t + 2)
                                if end == pos:
                                    rev = min(rev, d)
                                else:
                                    go = min(go, d)
                        ii = nxt[0] + nxt[1] * w
                        changed = [int(all_[:2, ii].min() - vals[0]), int(all_[2:4, ii].min() - vals[1])]
                        records.append({'geometry': r['geometry'], 'family': r['family'], 'name': r['name'], 't': t, 'a': ix, 'stock': [f, hp], 'readings': vals, 'next_delta': changed, 'true_costs': [old, after, rev, go], 'wrong': int(after >= 16000 or 1 + after >= old + 2), 'fatal': int(after >= 16000), 'reverse': int(rev < go and rev < 16000), 'simple': [out[0, ix, kind], out[1, ix, kind], out[1, ix, 2], out[1, ix, 3], min(f - vals[0], 2 * hp - 1 - vals[1]) / 8], 'probe': z[:, ix, :].tolist()})
            pref = [(m, q) for _, m, q in moves if all_[aim, q[0] + q[1] * w] < all_[aim, idx]]
            if not pref or rng.random() < 0.2:
                pref = [(m, q) for _, m, q in moves if q != prior] or [(m, q) for _, m, q in moves]
            prior = pos
            move, pos = pref[int(rng.integers(len(pref)))]
            pair = vals
            if pos in pts:
                break
    write(folder / 'cases.json', records)
    fit = np.array([int(z['geometry'][:6], 16) % 3 != 1 for z in records])
    baseX = np.array([z['simple'] for z in records])
    probes = np.array([z['probe'] for z in records]).reshape(len(records), -1)
    summary = {'maps': len(rows), 'decisions': len({(r['geometry'], r['t']) for r in records}), 'actions': len(records), 'heldout_maps': len({r['geometry'] for r, k in zip(records, fit) if not k})}
    for target in ('wrong', 'fatal', 'reverse'):
        y = np.array([z[target] for z in records])
        comp = {}
        for key, X in [('descent', baseX[:, :2]), ('descent_plan_stock', baseX), ('plus_probe', np.c_[baseX, probes])]:
            mu = X[fit].mean(0)
            std = np.maximum(X[fit].std(0), 0.04)
            xx = np.c_[np.ones(len(X)), np.clip((X - mu) / std, -5, 5)]
            wgt = np.zeros(xx.shape[1])
            pen = np.diag([0.1] + [12.0] * (xx.shape[1] - 1))
            for _ in range(24):
                pp = 1 / (1 + np.exp(-np.clip(xx[fit] @ wgt, -25, 25)))
                jac = xx[fit].T @ ((pp * (1 - pp))[:, None] * xx[fit]) + pen
                wgt -= np.linalg.solve(jac, xx[fit].T @ (pp - y[fit]) + pen @ wgt)
            pred = 1 / (1 + np.exp(-np.clip(xx[~fit] @ wgt, -25, 25)))
            yt = y[~fit]
            pos = pred[yt == 1]
            neg = pred[yt == 0]
            auc = float(np.mean([(np.sum(z > neg) + 0.5 * np.sum(z == neg)) / len(neg) for z in pos])) if len(pos) and len(neg) else None
            comp[key] = {'n': len(yt), 'positives': int(yt.sum()), 'brier': float(np.mean((pred - yt) ** 2)), 'auc': auc}
        summary[target] = comp
    write(folder / 'summary.json', summary)
    print(summary, flush=True)
if __name__ == '__main__':
    main()
