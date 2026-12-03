from common import *
from topology import conditional
from maze.grid import destination, wave, locations
import argparse, itertools

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--count', type=int, default=320)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    selected = bank('large')[6400:]
    rng = np.random.default_rng(717325)
    rng.shuffle(selected)
    selected = selected[a.offset:a.offset + a.count]
    rows = []
    folder = HERE / a.output
    folder.mkdir(exist_ok=True)
    for i, r in enumerate(selected):
        path = folder / (r['name'] + '.json')
        if path.exists():
            rows.append(json.loads(path.read_bytes()))
            continue
        env = env_for(r)
        v = env.view
        fields = [{p: d for p, d, _ in wave(env.level.grid, locations(env.level.grid, k))} for k in 'FR']
        directions = []
        for m in MOVES:
            q = destination(v.window, (1, 1), m)
            if q is None:
                directions.append([None, None])
                continue
            dx, dy = m.value
            directions.append([int(d[v.position[0] + dx, v.position[1] + dy] < d[v.position]) for d in fields])
        result = {}
        for module in ['topo.dll', 'guided.dll']:
            sample = conditional(v, (None, None), 28, 'maps6400.bin', module)
            if sample is not None:
                mask, out, info = sample
                result[module] = {'actual': directions, 'info': info.tolist(), 'gradients': out[:, :, :2].tolist(), 'plan': out[:, :, 2:4].tolist()}
        obj = {'name': r['name'], 'geometry': r['geometry'], 'family': r['family'], 'modes': result}
        write(path, obj)
        rows.append(obj)
    summary = {}
    for module in ['topo.dll', 'guided.dll']:
        es = [r['modes'][module] for r in rows if module in r['modes']]
        scores = {}
        for group in [0, 1, 2]:
            pos = []
            brier = []
            for e in es:
                for k in range(2):
                    votes = np.array(e['gradients'])[group, :, k]
                    known = np.array([z[k] is not None for z in e['actual']])
                    truth = np.array([z[k] or 0 for z in e['actual']])
                    best = np.where(known, votes, -1).argmax()
                    pos.append(truth[best])
                    brier.extend((votes[known] - truth[known]) ** 2)
            scores[str(group)] = [float(np.mean(pos)), float(np.mean(brier))]
        stats = np.array([e['info'] for e in es])
        summary[module] = {'states': len(es), 'exact_states': int((stats[:, 1] == 0).sum()), 'median_minimum_error': float(np.median(stats[:, 1])), 'avg_exact': float(stats[:, 2].mean()), 'distinct_exact_prior_on_eligible': float(stats[stats[:, 1] == 0, 12].mean()), 'oracle_gradient_pick_and_brier': scores}
    write(folder / 'summary.json', summary)
    print(summary, flush=True)
if __name__ == '__main__':
    main()
