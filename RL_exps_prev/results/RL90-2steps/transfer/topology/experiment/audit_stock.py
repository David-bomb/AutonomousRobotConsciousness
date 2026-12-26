from common import *
from topology import conditional
from maze.grid import wave, locations, destination
from collections import Counter
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--count', type=int, default=240)
    ap.add_argument('--output', required=True)
    ap.add_argument('--modules', default='connected.dll,joint.dll')
    a = ap.parse_args()
    rows = bank('large')[6400:]
    np.random.default_rng(717325).shuffle(rows)
    records = []
    folder = HERE / a.output
    folder.mkdir(exist_ok=True)
    for r in rows[:a.count]:
        env = env_for(r)
        g = env.level.grid
        v = env.view
        sites = [p for k in 'FR' for p in locations(g, k)]
        D = [{p: d for p, d, _ in wave(g, [s])} for s in sites]
        i0 = 0 if r['fuel'] < r['health'] else 2
        small = min(r['fuel'], r['health'])
        large = max(r['fuel'], r['health'])
        df = small - r['first_witness_margin']
        dl = large - df - r['second_witness_margin']
        pairs = [(i, j) for i in range(i0, i0 + 2) for j in range(2 - i0, 4 - i0) if D[i][v.position] == df and D[i][sites[j]] == dl]
        assert pairs
        first = set((i for i, j in pairs))
        truth = []
        for m in MOVES:
            nx = destination(g, v.position, m)
            truth.append(None if nx is None else [min((D[i][nx] for i in range(k, k + 2))) < min((D[i][v.position] for i in range(k, k + 2))) for k in (0, 2)] + [any((D[i][nx] < df for i in first))])
        obs = {}
        for mod in a.modules.split(','):
            sample = conditional(v, (None, None), 28, 'maps6400.bin', mod)
            if sample is not None:
                mask, out, info = sample
                obs[mod] = {'info': info.tolist(), 'modes': [out[l][:, [0, 1, 3]].tolist() for l in range(3)]}
        records.append({'name': r['name'], 'geometry': r['geometry'], 'family': r['family'], 'pairs': pairs, 'truth': truth, 'obs': obs})
    summary = {}
    for mod in a.modules.split(','):
        rr = [r for r in records if mod in r['obs']]
        exact = [r['obs'][mod]['info'][1] == 0 for r in rr]
        scores = {}
        for j in range(3):
            val = []
            for r in rr:
                q = np.array(r['obs'][mod]['modes'][j])
                mask = np.array([z is not None for z in r['truth']])
                truth = np.array([z or [False] * 3 for z in r['truth']])
                pred = np.where(mask[:, None], q, -1).argmax(0)
                val.append([*(truth[pred[k], k] for k in range(3)), *np.mean((q[mask] - truth[mask]) ** 2, axis=0)])
            scores[str(j)] = np.mean(val, axis=0).tolist()
        summary[mod] = {'states': len(rr), 'exact': sum(exact), 'scores_F_R_specific_then_Brier': scores}
    write(folder / 'cases.json', records)
    write(folder / 'summary.json', summary)
    print(summary, flush=True)
if __name__ == '__main__':
    main()
