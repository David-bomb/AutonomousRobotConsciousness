"""Independent Python verification of actual grids exported by the native posterior."""
from common import *
from topology import conditional, engine, INT
from maze.interface import Observation
from maze.grid import locations, destination, wave, cell
from maze.memory import CellMemory
from collections import Counter
import argparse, ctypes

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', type=int, default=160)
    ap.add_argument('--output', required=True)
    ap.add_argument('--module', default='connected.dll')
    a = ap.parse_args()
    folder = HERE / a.output
    folder.mkdir(exist_ok=True)
    rows = bank('large')[6400:]
    rng = np.random.default_rng(2184322)
    rng.shuffle(rows)
    stats = Counter()
    family = {}
    raw = []
    lib = engine('maps6400.bin', a.module)
    lib.enable_examples.argtypes = [ctypes.c_int]
    lib.copy_example.argtypes = [ctypes.c_int, np.ctypeslib.ndpointer(dtype='uint8'), INT]
    lib.copy_example.restype = ctypes.c_int
    lib.enable_examples(1)
    for r in rows[:a.maps]:
        grid = tuple(r['grid'])
        A = locations(grid, 'A')[0]
        B = locations(grid, 'B')[0]
        w = len(grid[0])
        h = len(grid)
        grid = tuple((row.replace('A', '.') for row in grid))
        sites = {p: k for k in 'FR' for p in locations(grid, k)}
        dist = [{p: d for p, d, _ in wave(grid, locations(grid, k))} for k in 'FR']
        memory = CellMemory(w, h, sites)
        prev = None
        point = A
        move = None
        pair = (None, None)
        for step in range(4):
            x, y = point
            window = tuple((''.join((cell(grid, x + i, y + j) for i in (-1, 0, 1))) for j in (-1, 0, 1)))
            mem = memory.update(point, window)
            vals = [d[point] for d in dist]
            v = Observation(mem, window, point, B[0] - x, B[1] - y, *vals, r['fuel'] - step, r['health'] - step // 2, move, None if move is None else True)
            if step in (1, 3):
                sample = conditional(v, pair, 28, 'maps6400.bin', a.module)
                if sample is not None:
                    mask, out, info = sample
                    examples = []
                    seen = set()
                    stats['eligible'] += 1
                    stats['exact_states'] += info[1] == 0
                    stats['joint_states'] += info[12] >= 2 and info[1] == 0
                    for i in range(8):
                        cells = np.zeros(w * h, 'u1')
                        labels = np.zeros(3, 'i4')
                        n = lib.copy_example(i, cells, labels)
                        if not n:
                            break
                        assert n == w * h
                        hyp = tuple((''.join(('.' if b else '#' for b in row)) for row in cells.reshape(h, w)))
                        digest = hashlib.sha256(''.join(hyp).encode()).hexdigest()
                        assert digest not in seen
                        seen.add(digest)
                        assert all((c == '?' or (c == '#') == (g == '#') for rr, gg in zip(mem, hyp) for c, g in zip(rr, gg)))
                        assert hyp[B[1]][B[0]] != '#'
                        assert len(list(wave(hyp, [point]))) == int(cells.sum())
                        read = []
                        for k in 'FR':
                            lens = {p: d for p, d, _ in wave(hyp, [p for p, s in sites.items() if k == s])}
                            read.append((lens[point], lens[prev]))
                        assert read == list(zip(vals, pair)), (r['name'], read, vals, pair)
                        examples.append({'ancestor': int(labels[0]), 'family': int(labels[1]), 'tier': int(labels[2]), 'sha256': digest, 'grid': hyp, 'four_checked': read})
                        stats['verified_worlds'] += 1
                    assert (len(examples) > 0) == (info[1] == 0)
                    stats['verified_distinct_ancestor_pairs'] += len(examples) >= 2
                    rec = {'name': r['name'], 'geometry': r['geometry'], 'family': r['family'], 'step': step, 'origin': prev, 'position': point, 'goal': B, 'resources': [v.fuel, v.health], 'readings': vals, 'previous': pair, 'view': mem, 'info': info.tolist(), 'examples': examples, 'true_gradients': [[int(d.get((x + m.value[0], y + m.value[1]), 9999) < d[point]) for d in dist] if mask[k] else None for k, m in enumerate(MOVES)], 'pred': out[:, :, :2].tolist()}
                    raw.append(rec)
                    family.setdefault(r['family'], Counter()).update({'states': 1, 'exact': bool(examples), 'worlds': len(examples)})
            choices = [(m, q) for m in MOVES if (q := destination(grid, point, m)) is not None and q not in sites and (q != B)]
            choices = [(m, q) for m, q in choices if q != prev] or choices
            if not choices:
                break
            prev = point
            move, point = choices[int(rng.integers(len(choices)))]
            pair = vals
    write(folder / 'examples.json', raw)
    summary = {'count': {k: int(v) for k, v in stats.items()}, 'family': {k: dict(v) for k, v in family.items()}, 'seed': 2184322, 'training_partition': 'large[6400:8000]', 'reference': 'separate maze.grid.wave over each exported completion, compare observed cells and all roads connected'}
    write(folder / 'summary.json', summary)
    print(summary, flush=True)
if __name__ == '__main__':
    main()
