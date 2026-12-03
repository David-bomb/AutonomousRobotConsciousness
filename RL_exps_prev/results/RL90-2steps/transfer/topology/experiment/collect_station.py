from common import *
from station_model import specific_features
from maze.grid import destination, cell
from maze.interface import Observation
from maze.memory import CellMemory
import ctypes, argparse

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--count', type=int, default=8000)
    cli.add_argument('--output', required=True)
    a = cli.parse_args()
    folder = HERE / a.output
    folder.mkdir(exist_ok=True)
    rows = bank('large')[:a.count]
    lib = ctypes.CDLL(str(HERE / 'train_routes.dll'))
    ints = np.ctypeslib.ndpointer(dtype='int32', flags='C_CONTIGUOUS')
    short = np.ctypeslib.ndpointer(dtype='int16', flags='C_CONTIGUOUS')
    lib.route_fields.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ints, short, short]
    lib.route_targets.argtypes = [short, ctypes.c_int, ints, *[ctypes.c_int] * 4, short]
    rng = np.random.default_rng(4132803)
    for block in range(0, len(rows), 160):
        out = folder / f'block-{block:04d}.npz'
        saved = out.exists()
        features = []
        targets = []
        ids = []
        stamps = []
        regs = []
        for index, r in enumerate(rows[block:block + 160], block):
            g = tuple(r['grid'])
            w = len(g[0])
            h = len(g)
            flat = ''.join(g)
            sites = np.array([i for k in 'FRB' for i, c in enumerate(flat) if c == k], dtype='i4')
            origin = flat.index('A')
            start = (origin % w, origin // w)
            g = tuple((row.replace('A', '.') for row in g))
            all_ = np.empty((5, w * h), 'i2')
            legs = np.empty((5, 2, w * h), 'i2')
            lib.route_fields(flat.encode(), w, h, sites, all_, legs)
            first = 0 if r['fuel'] < r['health'] else 2
            small = min(r['fuel'], r['health'])
            large = max(r['fuel'], r['health'])
            df = small - r['first_witness_margin']
            dl = large - df - r['second_witness_margin']
            pairs = [(i, j) for i in range(first, first + 2) for j in range(2 - first, 4 - first) if all_[i, origin] == df and all_[i, sites[j]] == dl]
            assert pairs
            masked = [{i for i, j in pairs}, {j for i, j in pairs}]
            points = [(int(s % w), int(s // w)) for s in sites]
            memory = CellMemory(w, h, {p: k for p, k in zip(points, 'FFRRB') if k != 'B'})
            pos = start
            prior = None
            move = None
            pair = (None, None)
            mode = int(index % 5)
            aim = pairs[int(rng.integers(len(pairs)))][0] if mode < 2 else int(np.argmin(all_[:2, origin])) if mode == 2 else int(np.argmin(all_[2:4, origin])) + 2 if mode == 3 else 4
            for t in range(15):
                x, y = pos
                idx = x + y * w
                window = tuple((''.join((cell(g, x + i, y + j) for i in (-1, 0, 1))) for j in (-1, 0, 1)))
                mem = memory.update(pos, window)
                vals = [int(all_[:2, idx].min()), int(all_[2:4, idx].min())]
                f = r['fuel'] - t
                hp = r['health'] - t // 2
                if min(f, hp) <= 0:
                    break
                if t in (0, 1, 3, 7, 11, 14):
                    v = Observation(mem, window, pos, points[4][0] - x, points[4][1] - y, *vals, f, hp, move, True if t else None)
                    target = np.zeros((5, 4), 'f4')
                    target[:2, 0] = all_[:2, idx] == vals[0]
                    target[2:4, 0] = all_[2:4, idx] == vals[1]
                    target[:2, 0] /= target[:2, 0].sum()
                    target[2:4, 0] /= target[2:4, 0].sum()
                    for j, hit in enumerate(masked, 1):
                        target[list(hit), j] = 1 / len(hit)
                    cost = np.empty(5, 'i2')
                    lib.route_targets(legs, w * h, sites, idx, f, hp, t % 2, cost)
                    if cost.min() < 16000:
                        target[:, 3] = cost == cost.min()
                        target[:, 3] /= target[:, 3].sum()
                    features.append(specific_features(v, pair).astype('f2'))
                    targets.append(target)
                    ids.append(index)
                    stamps.append(t)
                    regs.append([idx, f, hp, *vals, *cost])
                moves = [(m, q) for m in MOVES if (q := destination(g, pos, m)) is not None]
                preferred = [(m, q) for m, q in moves if all_[aim, q[0] + q[1] * w] < all_[aim, idx]]
                if rng.random() < (0.08 if mode < 2 else 0.23) or not preferred:
                    preferred = [(m, q) for m, q in moves if q != prior] or moves
                prior = pos
                move, pos = preferred[int(rng.integers(len(preferred)))]
                pair = vals
                if pos in points:
                    break
        if saved:
            continue
        np.savez_compressed(out, x=np.stack(features), labels=np.stack(targets), ids=np.asarray(ids, 'i4'), t=np.asarray(stamps, 'i2'), measure=np.asarray(regs, 'i2'))
        print('station labels', block + len(rows[block:block + 160]), flush=True)
    write(folder / 'bank.json', {'maps': [(r['name'], r['geometry']) for r in rows], 'seed': 4132803, 'native_teacher': 'train_routes.dll', 'samples': [0, 1, 3, 7, 11, 14]})
if __name__ == '__main__':
    main()
